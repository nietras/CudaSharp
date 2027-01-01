namespace CudaSharp.Vision;

static class VisionTransformerKernels
{
    public const string Source = """
        template<int Elements, bool Add> struct Position {
            static __device__ void forward(Args a) {
                int i = index();
                if (i < a.count) a.y[i] = a.x[i]+a.p[i%Elements];
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i < a.count) put<Add>(a.dx, i, a.dy[i]);
            }
            static __device__ void weights(Args a) {
                int i = index();
                if (i >= Elements) return;
                float g = 0.f;
                for (int n = 0; n < a.n; ++n) g += a.dy[n*Elements+i];
                a.dp[i] = g;
            }
        };

        template<int C, int Area, unsigned Epsilon, bool Add> struct TokenNorm {
            static __device__ int token() { return blockIdx.x*64+threadIdx.x/32*8+threadIdx.x%8; }
            static __device__ int pos(int s, int c) { return (s/Area*C+c)*Area+s%Area; }
            static __device__ float acrossChannels(float x) {
                x += __shfl_xor_sync(0xffffffff, x, 16);
                return x+__shfl_xor_sync(0xffffffff, x, 8);
            }
            static __device__ void forward(Args a) {
                int s = token(), lane = threadIdx.x%32/8;
                bool valid = s < a.n*Area;
                float m = 0.f, v = 0.f;
                if (valid) for (int c = lane; c < C; c += 4) m += a.x[pos(s, c)];
                m = acrossChannels(m)/C;
                if (valid) for (int c = lane; c < C; c += 4) {
                    float z = a.x[pos(s, c)]-m;
                    v += z*z;
                }
                float inv = rsqrtf(acrossChannels(v)/C+__uint_as_float(Epsilon));
                if (!valid) return;
                if (!lane && a.training) ((float2*)a.aux)[s] = make_float2(m, inv);
                for (int c = lane; c < C; c += 4) {
                    int i = pos(s, c);
                    a.y[i] = (a.x[i]-m)*inv*a.p[c]+a.p[C+c];
                }
            }
            static __device__ void backward(Args a) {
                int s = token(), lane = threadIdx.x%32/8;
                bool valid = s < a.n*Area;
                float2 stats = valid ? ((const float2*)a.aux)[s] : make_float2(0.f, 0.f);
                float g = 0.f, gx = 0.f;
                if (valid) for (int c = lane; c < C; c += 4) {
                    int i = pos(s, c);
                    float d = a.dy[i]*a.p[c];
                    g += d;
                    gx += d*(a.x[i]-stats.x)*stats.y;
                }
                g = acrossChannels(g)/C;
                gx = acrossChannels(gx)/C;
                if (!valid) return;
                for (int c = lane; c < C; c += 4) {
                    int i = pos(s, c);
                    float z = (a.x[i]-stats.x)*stats.y;
                    put<Add>(a.dx, i, stats.y*(a.dy[i]*a.p[c]-g-z*gx));
                }
            }
            static __device__ void weights(Args a) {
                int c = blockIdx.x;
                float scale = 0.f, bias = 0.f;
                for (int s = threadIdx.x; s < a.n*Area; s += 256) {
                    int i = pos(s, c);
                    float2 stats = ((const float2*)a.aux)[s];
                    float g = a.dy[i];
                    scale += g*(a.x[i]-stats.x)*stats.y;
                    bias += g;
                }
                scale = sum(scale);
                bias = sum(bias);
                if (!threadIdx.x) {
                    a.dp[c] = scale;
                    a.dp[C+c] = bias;
                }
            }
        };

        #if VISION_PRECISION
        __device__ unsigned attentionBits(Feature x) { return x.bits; }
        __device__ unsigned attentionBits(float x) { return Feature::encode(x); }
        #endif

        // A CTA owns 16 queries (forward and dQ) or 16 keys (dK and dV).
        // Only row log denominators and deltas survive between kernels.
        template<int Heads, int D, int T, bool Add> struct Attention {
            static constexpr int Rows = 16, Tiles = (T+Rows-1)/Rows;
            static constexpr int MaxStride = 48*1024/(2*Rows*sizeof(float));
            static_assert(T <= MaxStride, "Attention tile exceeds the shared-memory budget");
            static constexpr int Stride = T == MaxStride ? T : T|1;
            int rows, row, state, sample, head, offset, output;
            __device__ Attention() {
                row = blockIdx.x%Tiles*Rows;
                rows = min(T-row, Rows);
                state = blockIdx.x/Tiles;
                sample = state/Heads;
                head = state%Heads;
                offset = (sample*3*Heads+head)*D*T;
                output = state*D*T;
            }
            static __device__ float scale() { return rsqrtf(float(D)); }
            static __device__ float gradientScale(Args a) { return VISION_PRECISION == 2 ? a.n : 1.f; }
            static __device__ int position(int c, int t) { return c*T+t; }
            __device__ const Feature* q(Args a) const { return a.x+offset; }
            __device__ const Feature* k(Args a) const { return q(a)+Heads*D*T; }
            __device__ const Feature* v(Args a) const { return k(a)+Heads*D*T; }
            __device__ float* lse(Args a) const { return a.aux+state*T; }
            __device__ float* delta(Args a) const { return lse(a)+a.n*Heads*T; }

            template<int N, int K, class A, class B, class Store>
            __device__ void product(A a, B b, Store store) const {
                #if VISION_PRECISION
                constexpr int Cols = (N+7)/8;
                for (int tile = threadIdx.x/32; tile < Cols; tile += 8) {
                    matrixTile(0, tile*8, 0, K,
                        [&](int r, int d) { return r < rows && d < K ? attentionBits(a(r, d)) : 0u; },
                        [&](int d, int c) { return d < K && c < N ? attentionBits(b(d, c)) : 0u; },
                        [&](int r, int c, float x) { if (r < rows && c < N) store(r, c, x); });
                }
                #else
                for (int i = threadIdx.x; i < rows*N; i += 256) {
                    int r = i/N, c = i%N;
                    float x = 0.f;
                    #pragma unroll 1
                    for (int d = 0; d < K; ++d) x += a(r, d)*b(d, c);
                    store(r, c, x);
                }
                #endif
            }

            template<bool Transpose> __device__ void scores(Args a, float* s) const {
                const Feature *left = Transpose ? k(a) : q(a), *right = Transpose ? q(a) : k(a);
                product<T, D>(
                    [&](int r, int d) { return left[position(d, row+r)]; },
                    [&](int d, int c) { return right[position(d, c)]; },
                    [&](int r, int c, float x) { s[r*Stride+c] = x*scale(); });
            }

            __device__ void normalize(Args a, float* s) const {
                int lane = threadIdx.x%32;
                for (int r = threadIdx.x/32; r < rows; r += 8) {
                    auto p = s+r*Stride;
                    float peak = -__int_as_float(0x7f800000);
                    for (int j = lane; j < T; j += 32) peak = fmaxf(peak, p[j]);
                    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, d));
                    peak = __shfl_sync(0xffffffff, peak, 0);
                    float sumP = 0.f;
                    for (int j = lane; j < T; j += 32) sumP += expf(p[j]-peak);
                    float z = peak+logf(__shfl_sync(0xffffffff, warpSum(sumP), 0));
                    if (!lane && a.training) lse(a)[row+r] = z;
                    for (int j = lane; j < T; j += 32) p[j] = expf(p[j]-z);
                }
            }

            template<bool Transpose> __device__ void adjoint(Args a, float* p, float* ds) const {
                auto dy = a.dy+output;
                float factor = gradientScale(a);
                product<T, D>(
                    [&](int r, int d) {
                        if constexpr (Transpose) return float(v(a)[position(d, row+r)]);
                        else return dy[position(d, row+r)]*factor;
                    },
                    [&](int d, int c) {
                        if constexpr (Transpose) return dy[position(d, c)]*factor;
                        else return float(v(a)[position(d, c)]);
                    },
                    [&](int r, int c, float x) { ds[r*Stride+c] = x; });
                __syncthreads();
                int lane = threadIdx.x%32;
                for (int r = threadIdx.x/32; r < rows; r += 8) {
                    auto pr = p+r*Stride;
                    auto g = ds+r*Stride;
                    float local = 0.f;
                    for (int j = lane; j < T; j += 32) {
                        int query = Transpose ? j : row+r;
                        pr[j] = expf(pr[j]-lse(a)[query]);
                        if constexpr (!Transpose) local += pr[j]*g[j];
                    }
                    if constexpr (!Transpose) {
                        local = __shfl_sync(0xffffffff, warpSum(local), 0);
                        if (!lane) delta(a)[row+r] = local;
                    }
                    for (int j = lane; j < T; j += 32) {
                        float mean = Transpose ? delta(a)[j] : local;
                        g[j] = pr[j]*(g[j]-mean)*scale();
                    }
                }
                __syncthreads();
            }

            static __device__ void forward(Args a) {
                __shared__ float p[Rows*Stride];
                Attention op;
                op.template scores<false>(a, p);
                __syncthreads();
                op.normalize(a, p);
                __syncthreads();
                op.template product<D, T>(
                    [&](int r, int j) { return p[r*Stride+j]; },
                    [&](int j, int d) { return op.v(a)[position(d, j)]; },
                    [&](int r, int d, float x) { a.y[op.output+position(d, op.row+r)] = x; });
            }
            static __device__ void backward(Args a) {
                __shared__ float p[Rows*Stride], ds[Rows*Stride];
                Attention op;
                op.template scores<false>(a, p);
                op.template adjoint<false>(a, p, ds);
                op.template product<D, T>(
                    [&](int r, int j) { return ds[r*Stride+j]; },
                    [&](int j, int d) { return op.k(a)[position(d, j)]; },
                    [&](int r, int d, float x) {
                        put<Add>(a.dx, op.offset+position(d, op.row+r), x/gradientScale(a));
                    });
            }
            static __device__ void backwardKV(Args a) {
                __shared__ float p[Rows*Stride], ds[Rows*Stride];
                Attention op;
                op.template scores<true>(a, p);
                op.template adjoint<true>(a, p, ds);
                int dk = op.offset+Heads*D*T, dv = dk+Heads*D*T;
                op.template product<D, T>(
                    [&](int r, int j) { return ds[r*Stride+j]; },
                    [&](int j, int d) { return op.q(a)[position(d, j)]; },
                    [&](int r, int d, float x) {
                        put<Add>(a.dx, dk+position(d, op.row+r), x/gradientScale(a));
                    });
                op.template product<D, T>(
                    [&](int r, int j) { return p[r*Stride+j]; },
                    [&](int j, int d) { return a.dy[op.output+position(d, j)]*gradientScale(a); },
                    [&](int r, int d, float x) {
                        put<Add>(a.dx, dv+position(d, op.row+r), x/gradientScale(a));
                    });
            }
        };
        """;
}
