__device__ int wrap(int x, int n) {
    if (x < 0) return x + n;
    if (x >= n) return x - n;
    return x;
}

__device__ float neighbors(const float *u, int i, int n) {
    int x = i % n, y = i / n;
    return u[y*n + wrap(x-1,n)] + u[y*n + wrap(x+1,n)]
        + u[wrap(y-1,n)*n+x] + u[wrap(y+1,n)*n+x];
}

__device__ bool edge(int i, int n) {
    int x=i%n, y=i/n;
    return x==0 || y==0 || x==n-1 || y==n-1;
}

extern "C" __global__ void wave(const float *current, float *previous, int n, int fixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    previous[i] = fixed && edge(i,n) ? 0.0f
        : current[i] + 0.25f*neighbors(current,i,n) - previous[i];
}

__device__ void reaction(float u, float v, float feed, float kill, float &ru, float &rv) {
    float uvv = u*v*v;
    ru = -uvv+feed*(1.0f-u);
    rv = uvv-(feed+kill)*v;
}

extern "C" __global__ void gray(const float *u, const float *v, float *U, float *V,
                                int n, float dt, float feed, float kill) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    float ru, rv;
    reaction(u[i],v[i],feed,kill,ru,rv);
    U[i] = u[i]+dt*(0.16f*(neighbors(u,i,n)-4.0f*u[i])+ru);
    V[i] = v[i]+dt*(0.08f*(neighbors(v,i,n)-4.0f*v[i])+rv);
}

extern "C" __global__ void gray_reaction(const float *u, const float *v, float *r, float *s,
                                         int n, float feed, float kill) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n*n) reaction(u[i],v[i],feed,kill,r[i],s[i]);
}

extern "C" __global__ void gray_diffusion(const float *u, const float *v, float *U, float *V,
                                          const float *r, const float *s, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    U[i] = u[i]+dt*(0.16f*(neighbors(u,i,n)-4.0f*u[i])+r[i]);
    V[i] = v[i]+dt*(0.08f*(neighbors(v,i,n)-4.0f*v[i])+s[i]);
}

// The RHS is scaled by h^2. The periodic pressure solve uses the same Jacobi update.
extern "C" __global__ void jacobi(const float *u, const float *f, float *v,
                                   int n, float w, int periodic) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    v[i] = !periodic && edge(i,n) ? 0.0f
        : (1.0f-w)*u[i]+0.25f*w*(f[i]+neighbors(u,i,n));
}

extern "C" __global__ void clear(float *p, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) p[i]=0.0f;
}

extern "C" __global__ void residual(const float *u, const float *f, float *r, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    r[i] = edge(i,n) ? 0.0f : f[i]-(4.0f*u[i]-neighbors(u,i,n));
}

extern "C" __global__ void residual_norm(const float *u, const float *f, double *partials, int n) {
    __shared__ double sums[128];
    int thread = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    double total = 0.0;
    for (int i = blockIdx.x*blockDim.x + thread; i < n*n; i += stride) {
        double residual = u[i];
        if (!edge(i,n)) {
            residual = (double)f[i]+u[i-1]+u[i+1]+u[i-n]+u[i+n]-4.0*(double)u[i];
        }
        total += residual*residual;
    }
    sums[thread] = total;
    __syncthreads();
    for (int step = blockDim.x/2; step > 0; step /= 2) {
        if (thread < step) sums[thread] += sums[thread+step];
        __syncthreads();
    }
    if (thread == 0) partials[blockIdx.x] = sums[0];
}

extern "C" __global__ void residual_norm_finish(const double *partials, unsigned count, double *total) {
    // The host launches one block, and the first stage returns <=128 values.
    __shared__ double sums[128];
    unsigned i=threadIdx.x;
    sums[i]=i<count ? partials[i]:0.0;
    __syncthreads();
    for (unsigned step=blockDim.x/2;step;step/=2) {
        if (i<step) sums[i]+=sums[i+step];
        __syncthreads();
    }
    if (i==0) *total=sums[0];
}

extern "C" __global__ void restrict_residual(const float *fine, float *coarse, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    if (edge(i,n)) {
        coarse[i]=0.0f;
        return;
    }
    int stride=2*n-1, j=2*(i/n)*stride+2*(i%n);
    // Multiply the full-weighted residual by four for the coarser h^2 scaling.
    coarse[i]=fine[j]+0.5f*(fine[j-1]+fine[j+1]+fine[j-stride]+fine[j+stride])
        +0.25f*(fine[j-stride-1]+fine[j-stride+1]+fine[j+stride-1]+fine[j+stride+1]);
}

extern "C" __global__ void prolongate(const float *coarse, float *fine, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n || edge(i,n)) return;
    int x=i%n, y=i/n, stride=(n+1)/2;
    int j=(y/2)*stride+x/2, dx=x%2, dy=(y%2)*stride;
    fine[i]+=0.25f*(coarse[j]+coarse[j+dx]+coarse[j+dy]+coarse[j+dy+dx]);
}

struct ManualField {
    const float *data;
    int side, stride;

    __device__ float sample(float x, float y) const {
        int a=(int)floorf(x), b=(int)floorf(y);
        float dx=x-a, dy=y-b;
        int x0=wrap(a,side), x1=wrap(a+1,side);
        int y0=wrap(b,side), y1=wrap(b+1,side);
        float p=data[y0*stride+x0]*(1-dx)+data[y0*stride+x1]*dx;
        float q=data[y1*stride+x0]*(1-dx)+data[y1*stride+x1]*dx;
        return p*(1-dy)+q*dy;
    }
};

struct TextureField {
    unsigned long long object;
    float inverse_side;

    __device__ float sample(float x, float y) const {
        // Wrap requires normalized coordinates. Integer MAC indices locate texel centers.
        float s=(x+0.5f)*inverse_side, t=(y+0.5f)*inverse_side;
        float first, second, third, fourth;
        asm("tex.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4,{%5,%6}];"
            : "=f"(first), "=f"(second), "=f"(third), "=f"(fourth)
            : "l"(object), "f"(s), "f"(t));
        return first;
    }
};

template <typename Field>
__device__ void advect_cell(Field u, Field v, float center_u, float center_v,
                            float *U, float *V, int i, int n, float tau) {
    int x=i%n, y=i/n;
    float vy=v.sample(x-0.5f,y+0.5f);
    float ux=u.sample(x+0.5f,y-0.5f);
    U[i]=u.sample(x-tau*center_u,y-tau*vy);
    V[i]=v.sample(x-tau*ux,y-tau*center_v);
}

extern "C" __global__ void advect_mac(const float *u, const float *v, float *U, float *V,
                                      int n, float tau) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    advect_cell(ManualField{u,n,n},ManualField{v,n,n},u[i],v[i],U,V,i,n,tau);
}

extern "C" __global__ void advect_mac_pitched(const float *u, const float *v, float *U, float *V,
                                              int n, int pitch_u, int pitch_v, float tau) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    int x=i%n, y=i/n;
    advect_cell(ManualField{u,n,pitch_u},ManualField{v,n,pitch_v},u[y*pitch_u+x],v[y*pitch_v+x],U,V,i,n,tau);
}

extern "C" __global__ void advect_mac_texture(const float *u, const float *v, float *U, float *V,
                                               int n, int pitch_u, int pitch_v, float tau,
                                               unsigned long long texture_u, unsigned long long texture_v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    int x=i%n, y=i/n;
    float inverse_side=1.0f/n;
    advect_cell(TextureField{texture_u,inverse_side},TextureField{texture_v,inverse_side},
                u[y*pitch_u+x],v[y*pitch_v+x],U,V,i,n,tau);
}
extern "C" __global__ void diffuse_mac(const float *u, const float *v, float *U, float *V,
                                       int n, float r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    U[i]=(1.0f-4.0f*r)*u[i]+r*neighbors(u,i,n);
    V[i]=(1.0f-4.0f*r)*v[i]+r*neighbors(v,i,n);
}

extern "C" __global__ void pressure_rhs(const float *u, const float *v, float *f, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    int x=i%n, y=i/n;
    f[i]=-((u[y*n+wrap(x+1,n)]-u[i])+(v[wrap(y+1,n)*n+x]-v[i]));
}

extern "C" __global__ void project_mac(float *u, float *v, const float *p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*n) return;
    int x=i%n, y=i/n;
    u[i]-=p[i]-p[y*n+wrap(x-1,n)];
    v[i]-=p[i]-p[wrap(y-1,n)*n+x];
}
