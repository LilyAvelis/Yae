extern "C" __global__ void common(const unsigned long long* a, unsigned* out, int transposed) {
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=4096)return; unsigned u=i/64,v=i%64;
 unsigned long long x=0,y=0;
 if(!transposed){x=a[u]; y=a[v];} else {for(unsigned k=0;k<64;k++){x|=((a[k]>>u)&1ULL)<<k;y|=((a[k]>>v)&1ULL)<<k;}}
 out[i]=__popcll(x&y);
}
extern "C" __global__ void bfs(const unsigned long long* a,const unsigned* prev,unsigned* next,unsigned level) {
 unsigned v=blockIdx.x*blockDim.x+threadIdx.x;if(v>=64)return; unsigned d=prev[v];
 if(d==0xffffffffu) for(unsigned u=0;u<64;u++) if(prev[u]==level && ((a[u]>>v)&1ULL)){d=level+1;break;}
 next[v]=d;
}
extern "C" __global__ void diff(const unsigned long long* a,const unsigned long long* b,unsigned long long* added,unsigned long long* removed){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<64){added[i]=b[i]&~a[i];removed[i]=a[i]&~b[i];}}
extern "C" __global__ void signal(const unsigned long long* a,const float* w,const float* x,float* y,int transposed){
 unsigned j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=64)return;float sum=0;
 for(unsigned i=0;i<64;i++) if((a[i]>>j)&1ULL)sum+=x[i]*w[transposed?j*64+i:i*64+j];y[j]=sum>0?sum:0;
}
extern "C" __global__ void paths(const unsigned long long* a,const int* w,const int* prev,int* next){
 unsigned j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=64)return;int best=prev[j];
 for(unsigned i=0;i<64;i++)if(((a[i]>>j)&1ULL)&&prev[i]!=1000000000){int z=prev[i]+w[i*64+j];if(z<best)best=z;}next[j]=best;
}
extern "C" __global__ void common_batch(const unsigned long long* rows, unsigned* result, unsigned n, unsigned words) {
 unsigned pair=blockIdx.x*blockDim.x+threadIdx.x; if(pair>=n*n)return;
 unsigned u=pair/n,v=pair%n,total=0;
 for(unsigned k=0;k<words;k++)total+=__popcll(rows[u*words+k]&rows[v*words+k]);
 result[pair]=total;
}
extern "C" __global__ void weighted_diff(const unsigned long long* old_mask,const unsigned long long* new_mask,const int* old_w,const int* new_w,unsigned* result) {
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=4096)return;
 unsigned u=i/64,v=i%64; bool a=(old_mask[u]>>v)&1ULL,b=(new_mask[u]>>v)&1ULL;
 result[i]=!a&&b?1u:a&&!b?2u:a&&b&&old_w[i]!=new_w[i]?3u:0u;
}
extern "C" __global__ void bf_directed(const unsigned long long* mask,const int* w,const int* prev,int* next,unsigned n) {
 unsigned v=blockIdx.x*blockDim.x+threadIdx.x; if(v>=n)return; int best=prev[v];
 for(unsigned u=0;u<n;u++) if(((mask[u]>>v)&1ULL) && prev[u]!=1000000000) {
  int candidate=prev[u]+w[u*n+v]; if(candidate<best)best=candidate;
 } next[v]=best;
}
extern "C" __global__ void scale_common(const unsigned long long* rows,
                                      const unsigned* edges, unsigned edge_count,
                                      unsigned words, unsigned* out) {
    unsigned edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= edge_count) return;
    unsigned u = edges[2 * edge];
    unsigned v = edges[2 * edge + 1];
    unsigned common = 0, triangles = 0;
    for (unsigned k = 0; k < words; ++k) {
        unsigned long long shared = rows[u * words + k] & rows[v * words + k];
        unsigned count = __popcll(shared);
        common += count;
        unsigned first = k * 64;
        if (first > v) {
            triangles += count;
        } else if (first + 63 > v) {
            triangles += __popcll(shared & (~0ULL << (v - first + 1)));
        }
    }
    out[2 * edge] = common;
    out[2 * edge + 1] = triangles;
}

// The scaling fixtures are undirected, so a vertex row lists its incoming neighbors.
__device__ unsigned relax_distance(const unsigned long long* rows, const unsigned* prev,
                                   unsigned v, unsigned words, bool weighted) {
    unsigned best = prev[v];
    if (!weighted && best != 0xffffffffu) return best;
    for (unsigned k = 0; k < words; ++k) {
        unsigned long long neighbors = rows[v * words + k];
        while (neighbors) {
            unsigned u = k * 64 + __ffsll(neighbors) - 1;
            neighbors &= neighbors - 1;
            if (prev[u] == 0xffffffffu) continue;
            unsigned length = weighted ? (u + v) % 3 + 1 : 1;
            best = min(best, prev[u] + length);
        }
    }
    return best;
}

extern "C" __global__ void scale_bfs(const unsigned long long* rows, const unsigned* prev,
                                   unsigned* next, unsigned n, unsigned words,
                                   unsigned* changed) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    unsigned best = relax_distance(rows, prev, v, words, false);
    next[v] = best;
    if (changed && best != prev[v]) atomicExch(changed, 1u);
}

extern "C" __global__ void scale_diff(const unsigned long long* a,
                                    const unsigned long long* b,
                                    unsigned long long* added,
                                    unsigned long long* removed, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    added[i] = b[i] & ~a[i];
    removed[i] = a[i] & ~b[i];
}

extern "C" __global__ void scale_signal(const unsigned long long* rows,
                                      const float* x, float* y, unsigned n, unsigned words) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < words; ++k) {
        unsigned long long neighbors = rows[v * words + k];
        while (neighbors) {
            unsigned u = k * 64 + __ffsll(neighbors) - 1;
            neighbors &= neighbors - 1;
            sum += x[u] * float((u + v) % 3 + 1);
        }
    }
    y[v] = sum;
}

extern "C" __global__ void scale_path(const unsigned long long* rows, const unsigned* prev,
                                    unsigned* next, unsigned n, unsigned words,
                                    unsigned* changed) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    unsigned best = relax_distance(rows, prev, v, words, true);
    next[v] = best;
    if (changed && best != prev[v]) atomicExch(changed, 1u);
}

// Each source owns a CTA and all of its state fits in shared memory.
extern "C" __global__ void resident_distances(const unsigned long long* rows,
                                            const unsigned* sources, unsigned n, unsigned words,
                                            unsigned weighted, unsigned* output) {
    __shared__ unsigned first[1024], second[1024];
    unsigned* current = first;
    unsigned* next = second;
    unsigned source = sources[blockIdx.x];
    for (unsigned v = threadIdx.x; v < n; v += blockDim.x)
        current[v] = v == source ? 0u : 0xffffffffu;
    __syncthreads();
    for (unsigned round = 0; round < n; ++round) {
        bool changed = false;
        for (unsigned v = threadIdx.x; v < n; v += blockDim.x) {
            unsigned best = relax_distance(rows, current, v, words, weighted != 0);
            next[v] = best;
            changed |= best != current[v];
        }
        int any = __syncthreads_or(changed);
        unsigned* previous = current;
        current = next;
        next = previous;
        if (!any) break;
    }
    for (unsigned v = threadIdx.x; v < n; v += blockDim.x)
        output[blockIdx.x * n + v] = current[v];
}

// A finite distance needs a tight incoming edge unless it belongs to the
// source. Every edge from a reachable vertex must satisfy the triangle bound.
extern "C" __global__ void validate_distances(const unsigned long long* rows,
                                             const unsigned* sources, unsigned n, unsigned words,
                                             unsigned weighted, const unsigned* output,
                                             unsigned* status) {
    const unsigned inf = 0xffffffffu;
    const unsigned source = sources[blockIdx.x];
    const unsigned* distance = output + blockIdx.x * n;
    bool failed = false;
    for (unsigned v = threadIdx.x; v < n; v += blockDim.x) {
        const unsigned d = distance[v];
        failed |= (v == source && d != 0) || (v != source && d == 0);
        bool justified = v == source || d == inf;
        for (unsigned w = 0; w < words; ++w) {
            unsigned long long neighbors = rows[v * words + w];
            while (neighbors) {
                unsigned u = w * 64 + __ffsll(neighbors) - 1;
                neighbors &= neighbors - 1;
                if (distance[u] == inf) continue;
                unsigned weight = weighted ? (u + v) % 3 + 1 : 1;
                unsigned long long candidate = (unsigned long long)distance[u] + weight;
                failed |= d == inf || d > candidate;
                justified |= d == candidate;
            }
        }
        failed |= !justified;
    }
    int any = __syncthreads_or(failed);
    if (threadIdx.x == 0) status[blockIdx.x] = any;
}

extern "C" __global__ void frontier_overlay(const unsigned long long* atlas,
                                          const unsigned* frontiers,
                                          const unsigned long long* visited,
                                          unsigned words, unsigned active,
                                          unsigned jobs, unsigned long long* next) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= jobs * words) return;
    unsigned job = i / words;
    unsigned word = i % words;
    unsigned long long neighbors = 0;
    for (unsigned vertex = 0; vertex < active; ++vertex) {
        unsigned row = frontiers[job * active + vertex];
        neighbors |= atlas[row * words + word];
    }
    next[i] = neighbors & ~visited[i];
}
