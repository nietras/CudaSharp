namespace CudaSharp.Vision;

static class VisionKernels
{
    public const string Source = """
        #if VISION_PRECISION
        struct Feature {
            unsigned short bits;
            static __device__ unsigned short encode(float value) {
                unsigned short result;
                #if VISION_PRECISION == 1
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
                #else
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
                #endif
                return result;
            }
            __device__ operator float() const {
                #if VISION_PRECISION == 1
                return __uint_as_float((unsigned)bits << 16);
                #else
                float result;
                asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
                return result;
                #endif
            }
            __device__ void operator=(float value) { bits = encode(value); }
        };
        #else
        using Feature = float;
        #endif
        struct Control {
            float rate, decay, correction1, correction2, coefficient;
            unsigned seed;
            int augment;
        };
        struct Args {
            const Feature *x;
            Feature *y;
            float *dx, *dy, *p, *dp, *aux;
            const Feature *skip;
            float *dskip;
            const Control *control;
            Feature *w;
            float *scratch;
            int n, count;
            float rate;
            unsigned salt;
            int training;
        };

        __device__ int index() { return blockIdx.x * blockDim.x + threadIdx.x; }
        #if VISION_PRECISION
        __device__ void castWeights(Args a) {
            int i = index();
            if (i < a.count) a.w[i] = a.p[i];
        }
        __device__ float tensorAdjointFactor(Args a) { return VISION_PRECISION == 2 ? float(a.n) : 1.f; }
        __device__ void packAdjoints(Args a) {
            int i = index();
            if (i < a.count) ((Feature*)a.aux)[i] = a.dy[i]*tensorAdjointFactor(a);
        }
        #endif
        template<bool Add> __device__ void put(float *dst, int i, float value) {
            if (Add) dst[i] += value;
            else dst[i] = value;
        }
        __device__ float warpSum(float x) {
            for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
            return x;
        }
        // All reductions use 256-thread blocks.
        __device__ float sum(float x) {
            __shared__ float partial[8];
            int t = threadIdx.x;
            x = warpSum(x);
            __syncthreads();
            if (!(t & 31)) partial[t >> 5] = x;
            __syncthreads();
            int lane = t & 31;
            x = warpSum(lane < 8 ? partial[lane] : 0.f);
            return __shfl_sync(0xffffffff, x, 0);
        }

        #if VISION_PRECISION
        struct MmaAccumulator {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            __device__ void multiply(unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
                #if VISION_PRECISION == 1
                #define VISION_MMA "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                #else
                #define VISION_MMA "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                #endif
                asm(VISION_MMA "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                #undef VISION_MMA
            }
            template<class Store> __device__ void write(int row, int col, Store store) {
                store(row, col, d0);
                store(row, col+1, d1);
                store(row+8, col, d2);
                store(row+8, col+1, d3);
            }
        };
        __device__ unsigned packFeatures(unsigned lo, unsigned hi) { return lo | (hi << 16); }

        // Each warp computes a 16x8 output tile with FP32 accumulators. The accessors
        // supply the three matrix products without materializing transposed feature maps.
        template<class A, class B, class Store>
        __device__ void matrixTile(int row, int col, int start, int end, A a, B b, Store store) {
            int group = threadIdx.x%32/4, pair = threadIdx.x%4*2;
            row += group;
            MmaAccumulator result;
            #pragma unroll 1
            for (int k = start + pair; k < end + pair; k += 16) {
                unsigned a0 = packFeatures(a(row, k), a(row, k+1));
                unsigned a1 = packFeatures(a(row+8, k), a(row+8, k+1));
                unsigned a2 = packFeatures(a(row, k+8), a(row, k+9));
                unsigned a3 = packFeatures(a(row+8, k+8), a(row+8, k+9));
                unsigned b0 = packFeatures(b(k, col+group), b(k+1, col+group));
                unsigned b1 = packFeatures(b(k+8, col+group), b(k+9, col+group));
                result.multiply(a0, a1, a2, a3, b0, b1);
            }
            result.write(row, col+pair, store);
        }

        template<int C, int H, int W, int O, int Y, int X, int K, int S, int P, bool Bias, bool Add>
        struct TensorAffine {
            static constexpr int InArea = H*W, OutArea = Y*X, Taps = K*K, I = C*Taps;
            template<int Channels, int Area> static __device__ int offset(int channel, int sample) {
                return (sample/Area*Channels+channel)*Area+sample%Area;
            }
            static __device__ unsigned pixel(Args a, int i, int s) {
                if constexpr (K == 1 && S == 1 && P == 0) {
                    return a.x[offset<C, InArea>(i, s)].bits;
                }
                int k = i%Taps, y = s/X%Y*S+k/K-P, x = s%X*S+k%K-P;
                if ((unsigned)y >= H || (unsigned)x >= W) return 0;
                return a.x[((s/OutArea*C+i/Taps)*H+y)*W+x].bits;
            }
            static __device__ int adjointOffset(int i, int s) {
                if constexpr (K == 1 && S == 1 && P == 0) {
                    return offset<O, OutArea>(i, s);
                }
                int k = i%Taps, y = s/W%H+P-k/K, x = s%W+P-k%K;
                if ((unsigned)y >= Y*S || (unsigned)x >= X*S || y%S || x%S) return -1;
                return ((s/InArea*O+i/Taps)*Y+y/S)*X+x/S;
            }
            static __device__ unsigned adjoint(Args a, int i, int s, float factor) {
                int j = adjointOffset(i, s);
                return j >= 0 ? Feature::encode(a.dy[j]*factor) : 0;
            }
            static __device__ int warp() { return blockIdx.x*8 + threadIdx.x/32; }
            static __device__ float scale(Args a) { return tensorAdjointFactor(a); }
            static __device__ void forward(Args a) {
                int samples = a.n*OutArea, tiles = (samples+7)/8, w = warp();
                if (w >= (O+15)/16*tiles) return;
                matrixTile(w/tiles*16, w%tiles*8, 0, I,
                    [&](int o, int i) { return o < O && i < I ? a.w[o*I+i].bits : 0; },
                    [&](int i, int s) { return i < I && s < samples ? pixel(a, i, s) : 0; },
                    [&](int o, int s, float v) {
                        if (o < O && s < samples) a.y[offset<O, OutArea>(o, s)] = v + (Bias ? a.p[I*O+o] : 0.f);
                    });
            }
            static __device__ void backward(Args a) {
                int samples = a.n*InArea, tiles = (samples+7)/8, w = warp();
                if (w >= (C+15)/16*tiles) return;
                float factor = scale(a);
                matrixTile(w/tiles*16, w%tiles*8, 0, O*Taps,
                    [&](int c, int i) { return c < C && i < O*Taps ? a.w[i/Taps*I+c*Taps+i%Taps].bits : 0; },
                    [&](int i, int s) { return i < O*Taps && s < samples ? adjoint(a, i, s, factor) : 0; },
                    [&](int i, int s, float v) {
                        if (i < C && s < samples) put<Add>(a.dx, offset<C, InArea>(i, s), v/factor);
                    });
            }
            static __device__ int chunk(int samples, int maxSplits = 32) {
                return max(256, ((samples-1)/(maxSplits*16)+1)*16);
            }
            static __device__ void weights(Args a) {
                constexpr int Cols = (I+7)/8, Tiles = ((O+15)/16)*Cols;
                int samples = a.n*OutArea, span = chunk(samples), w = warp(), split = w/Tiles;
                int start = split*span, end = min(start+span, samples);
                if (start >= end) return;
                float factor = scale(a);
                matrixTile(w%Tiles/Cols*16, w%Cols*8, start, end,
                    [&](int o, int s) { return o < O && s < end ? Feature::encode(a.dy[offset<O, OutArea>(o, s)]*factor) : 0; },
                    [&](int s, int i) { return i < I && s < end ? pixel(a, i, s) : 0; },
                    [&](int o, int i, float v) {
                        if (o < O && i < I) a.scratch[split*I*O+o*I+i] = v;
                    });
            }
            static __device__ void finishWeights(Args a, int maxSplits = 32) {
                constexpr int Blocks = (I*O+255)/256;
                int samples = a.n*OutArea;
                if (Bias && blockIdx.x >= Blocks) {
                    int o = blockIdx.x-Blocks;
                    float db = 0.f;
                    for (int s = threadIdx.x; s < samples; s += 256) db += a.dy[offset<O, OutArea>(o, s)];
                    db = sum(db);
                    if (!threadIdx.x) a.dp[I*O+o] = db;
                    return;
                }
                int i = index();
                if (i >= I*O) return;
                int splits = (samples-1)/chunk(samples, maxSplits)+1;
                float dw = 0.f;
                for (int j = 0; j < splits; ++j) dw += a.scratch[j*I*O+i];
                a.dp[i] = dw/scale(a);
            }
        };

        // A CTA stages each operand once for its eight MMA warps. The padding
        // staggers bank addresses when warp lanes access different tile rows.
        template<int C, int H, int W, int O, int Y, int X, int K, int S, int P, bool Bias, bool Add, int MaxSplits>
        struct BlockedAffine : TensorAffine<C, H, W, O, Y, X, K, S, P, Bias, Add> {
            using Base = TensorAffine<C, H, W, O, Y, X, K, S, P, Bias, Add>;
            static constexpr int I = Base::I, Taps = Base::Taps, InArea = Base::InArea, OutArea = Base::OutArea;
            static constexpr int Tile = 32, Width = 64, Pitch = 40;
            static __device__ unsigned pair(const unsigned short *p) { return packFeatures(p[0], p[1]); }
            static __device__ unsigned gradient(Args a, int j, float factor) {
                if constexpr (K == 3) return ((const Feature*)a.aux)[j].bits;
                return Feature::encode(a.dy[j]*factor);
            }
            template<bool ARows, bool BColumns, class Left, class Right, class Store>
            static __device__ void product(int row, int col, int limit, int first, int end,
                                           Left lhs, Right rhs, Store store) {
                __shared__ unsigned short aTile[Tile][Pitch], bTile[Width][Pitch];
                int warp = threadIdx.x/32, group = threadIdx.x%32/4, lane = threadIdx.x%4*2;
                int m = warp/4*16+group, n = warp%4*8;
                MmaAccumulator firstHalf, secondHalf;
                #pragma unroll 1
                for (int k = first; k < end; k += Tile) {
                    #pragma unroll
                    for (int i = threadIdx.x; i < Tile*Tile; i += 256) {
                        int slow = i/Tile, fast = i%Tile;
                        int ar = ARows ? fast : slow, ak = ARows ? slow : fast;
                        aTile[ar][ak] = k+ak < end ? lhs(row+ar, k+ak) : 0;
                    }
                    #pragma unroll
                    for (int i = threadIdx.x; i < Tile*Width; i += 256) {
                        int bc = BColumns ? i%Width : i/Tile, bk = BColumns ? i/Width : i%Tile;
                        bTile[bc][bk] = col+bc < limit && k+bk < end ? rhs(k+bk, col+bc) : 0;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int fragment = 0; fragment < Tile; fragment += 16) {
                        int d = fragment+lane;
                        unsigned a0 = pair(&aTile[m][d]), a1 = pair(&aTile[m+8][d]);
                        unsigned a2 = pair(&aTile[m][d+8]), a3 = pair(&aTile[m+8][d+8]);
                        firstHalf.multiply(a0, a1, a2, a3,
                            pair(&bTile[n+group][d]), pair(&bTile[n+group][d+8]));
                        secondHalf.multiply(a0, a1, a2, a3,
                            pair(&bTile[Tile+n+group][d]), pair(&bTile[Tile+n+group][d+8]));
                    }
                    __syncthreads();
                }
                auto write = [&](int r, int c, float x) { if (c < limit) store(r, c, x); };
                firstHalf.write(row+m, col+n+lane, write);
                secondHalf.write(row+m, col+Tile+n+lane, write);
            }
            static __device__ void forward(Args a) {
                int count = a.n*OutArea, columns = (count+Width-1)/Width;
                product<false, true>(blockIdx.x/columns*Tile, blockIdx.x%columns*Width, count, 0, I,
                    [&](int o, int i) { return a.w[o*I+i].bits; },
                    [&](int i, int s) { return Base::pixel(a, i, s); },
                    [&](int o, int s, float x) {
                        a.y[Base::template offset<O, OutArea>(o, s)] = x+(Bias ? a.p[O*I+o] : 0.f);
                    });
            }
            static __device__ void backward(Args a) {
                if constexpr (K == 3 && S == 2 && P == 1 && H%2 == 0 && W%2 == 0) {
                    int count = a.n*(InArea/4), columns = (count+Width-1)/Width;
                    int blocks = C/Tile*columns, local = blockIdx.x%blocks;
                    int row = local/columns*Tile, col = local%columns*Width;
                    switch (blockIdx.x/blocks) {
                        case 0: backwardPhase<0, 0>(a, count, row, col); break;
                        case 1: backwardPhase<0, 1>(a, count, row, col); break;
                        case 2: backwardPhase<1, 0>(a, count, row, col); break;
                        case 3: backwardPhase<1, 1>(a, count, row, col); break;
                    }
                    return;
                }
                int count = a.n*InArea, columns = (count+Width-1)/Width;
                float factor = Base::scale(a);
                product<true, true>(blockIdx.x/columns*Tile, blockIdx.x%columns*Width, count, 0, O*Taps,
                    [&](int c, int i) { return a.w[i/Taps*I+c*Taps+i%Taps].bits; },
                    [&](int i, int s) {
                        int j = Base::adjointOffset(i, s);
                        return j >= 0 ? gradient(a, j, factor) : 0;
                    },
                    [&](int c, int s, float x) { put<Add>(a.dx, Base::template offset<C, InArea>(c, s), x/factor); });
            }
            // Stride two has four input parities. Only taps of matching parity see a real output gradient.
            template<int Py, int Px>
            static __device__ void backwardPhase(Args a, int count, int row, int col) {
                constexpr int Rows = Py+1, Cols = Px+1, PhaseTaps = Rows*Cols, PhaseArea = InArea/4;
                constexpr int HalfH = H/2, HalfW = W/2;
                float factor = Base::scale(a);
                product<true, true>(row, col, count, 0, O*PhaseTaps,
                    [&](int c, int i) {
                        int k = i%PhaseTaps, ky = 2*(k/Cols)+1-Py, kx = 2*(k%Cols)+1-Px;
                        return a.w[i/PhaseTaps*I+c*Taps+3*ky+kx].bits;
                    },
                    [&](int i, int s) {
                        int k = i%PhaseTaps;
                        int y = s/HalfW%HalfH+Py-k/Cols, x = s%HalfW+Px-k%Cols;
                        if ((unsigned)y >= Y || (unsigned)x >= X) return 0u;
                        return gradient(a, ((s/PhaseArea*O+i/PhaseTaps)*Y+y)*X+x, factor);
                    },
                    [&](int c, int s, float value) {
                        int y = 2*(s/HalfW%HalfH)+Py, x = 2*(s%HalfW)+Px;
                        put<Add>(a.dx, ((s/PhaseArea*C+c)*H+y)*W+x, value/factor);
                    });
            }
            static __device__ void weights(Args a) {
                constexpr int Columns = (I+Width-1)/Width, Tiles = O/Tile*Columns;
                int count = a.n*OutArea, chunk = Base::chunk(count, MaxSplits), split = blockIdx.x/Tiles;
                int first = split*chunk, end = min(first+chunk, count);
                float factor = Base::scale(a);
                product<false, false>(blockIdx.x%Tiles/Columns*Tile, blockIdx.x%Columns*Width, I, first, end,
                    [&](int o, int s) { return gradient(a, Base::template offset<O, OutArea>(o, s), factor); },
                    [&](int s, int i) { return Base::pixel(a, i, s); },
                    [&](int o, int i, float x) { a.scratch[split*O*I+o*I+i] = x; });
            }
            static __device__ void finishWeights(Args a) { Base::finishWeights(a, MaxSplits); }
        };
        #endif

        template<int C, int H, int W, int O, int Y, int X, int K, int S, int P, int G,
                 bool Bias, int Pool, bool Relu, bool Add, int Tile, int Outputs>
        struct Conv {
            static constexpr int IC = C/G, OC = O/G, F = IC*K*K, A = X*Y;
            static __device__ float pixel(Args a, int nc, int y, int x) {
                if constexpr (!P) return a.x[(nc*H+y)*W+x];
                // Keep the load address in the plane even for predicated border taps.
                int row = min(max(y, 0), H-1), col = min(max(x, 0), W-1);
                float value = a.x[(nc*H+row)*W+col];
                return row == y && col == x ? value : 0.f;
            }
            static __device__ void forward(Args a) {
                int i = index();
                if (i >= a.count/Outputs) return;
                // Each thread reuses a pixel across adjacent filters in the same group.
                int plane = i/A*Outputs, o = plane%O, nc = plane/O*C + o/OC*IC;
                int y = i/X%Y*Pool*S-P, x = i%X*Pool*S-P;
                float v[Outputs][Pool*Pool];
                #pragma unroll
                for (int t = 0; t < Outputs; ++t) {
                    #pragma unroll
                    for (int r = 0; r < Pool*Pool; ++r) v[t][r] = Bias ? a.p[O*F+o+t] : 0.f;
                }
                #pragma unroll (K == 1 ? 8 : 1)
                for (int c = 0; c < IC; ++c) {
                    #pragma unroll
                    for (int k = 0; k < K*K; ++k) {
                        #pragma unroll
                        for (int r = 0; r < Pool*Pool; ++r) {
                            float p = pixel(a, nc+c, y+k/K+r/Pool*S, x+k%K+r%Pool*S);
                            #pragma unroll
                            for (int t = 0; t < Outputs; ++t)
                                v[t][r] += a.p[(o+t)*F+c*K*K+k] * p;
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < Outputs; ++t) {
                    int j = (plane+t)*A+i%A;
                    if (Pool == 1) { a.y[j] = v[t][0]; continue; }
                    float best = Relu ? 0.f : v[t][0];
                    int arg = Relu ? -1 : 0;
                    #pragma unroll
                    for (int r = 0; r < Pool*Pool; ++r) {
                        if (v[t][r] > best) { best = v[t][r]; arg = r; }
                    }
                    a.y[j] = best;
                    if (a.training) ((signed char*)a.aux)[j] = arg;
                }
            }
            // Gather rather than scatter: overlapping receptive fields never race.
            static __device__ void backward(Args a) {
                int i = index();
                if (i >= a.n*(C/Tile)*H*W) return;
                int c = i/(H*W)%(C/Tile)*Tile, n = i/((C/Tile)*H*W);
                int y = i/W%H+P, x = i%W+P;
                float dx[Tile] = {};
                #pragma unroll
                for (int k = 0; k < K*K; ++k) {
                    int yy = y-k/K, xx = x-k%K;
                    if ((unsigned)yy >= Y*Pool*S || (unsigned)xx >= X*Pool*S || yy%S || xx%S) continue;
                    int pos = yy/(S*Pool)*X + xx/(S*Pool);
                    int r = yy/S%Pool*Pool + xx/S%Pool;
                    #pragma unroll 4
                    for (int b = 0; b < OC; ++b) {
                        int o = c/IC*OC+b, j = (n*O+o)*A+pos;
                        float g = (Pool == 1 || ((signed char*)a.aux)[j] == r) ? a.dy[j] : 0.f;
                        #pragma unroll
                        for (int t = 0; t < Tile; ++t)
                            dx[t] += g * a.p[o*F+(c%IC+t)*K*K+k];
                    }
                }
                #pragma unroll
                for (int t = 0; t < Tile; ++t)
                    put<Add>(a.dx, (n*C+c+t)*H*W+i%(H*W), dx[t]);
            }
            static __device__ void weights(Args a) {
                // One block reuses the output gradient and pooling decision for adjacent input channels.
                constexpr int tiles = F*O/Tile;
                int b = blockIdx.x, k = b%(K*K);
                if (Bias && b >= tiles) {
                    int o = b-tiles;
                    float db = 0.f;
                    for (int j = threadIdx.x; j < a.n*A; j += 256) {
                        int i = (j/A*O+o)*A+j%A;
                        if (Pool == 1 || ((signed char*)a.aux)[i] >= 0) db += a.dy[i];
                    }
                    db = sum(db);
                    if (!threadIdx.x) a.dp[F*O+o] = db;
                    return;
                }
                int w = b/(K*K)*Tile*K*K+k, o = w/F, c = o/OC*IC+w%F/(K*K);
                float dw[Tile] = {};
                #pragma unroll 2
                for (int j = threadIdx.x; j < a.n*A; j += 256) {
                    int n = j/A, i = (n*O+o)*A+j%A;
                    int r = Pool == 1 ? 0 : ((signed char*)a.aux)[i];
                    if (r < 0) continue;
                    int y = (j/X%Y*Pool+r/Pool)*S+k/K-P;
                    int x = (j%X*Pool+r%Pool)*S+k%K-P;
                    float g = a.dy[i];
                    #pragma unroll
                    for (int t = 0; t < Tile; ++t)
                        dw[t] += g * pixel(a, n*C+c+t, y, x);
                }
                __shared__ float partial[Tile][8];
                int warp = threadIdx.x/32, lane = threadIdx.x%32;
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    float v = warpSum(dw[t]);
                    if (!lane) partial[t][warp] = v;
                }
                __syncthreads();
                if (warp < Tile) {
                    float v = warpSum(lane < 8 ? partial[warp][lane] : 0.f);
                    if (!lane) a.dp[w+warp*K*K] = v;
                }
            }
        };

        template<int I, int O, bool Bias, bool Add> struct Dense {
            // One block owns the sample through projection, softmax, loss and the input adjoint.
            static __device__ void classifier(Args a) {
                __shared__ float logits[32], grad[32];
                int n = blockIdx.x, t = threadIdx.x, lane = t%32;
                for (int o = t/32; o < O; o += 8) {
                    float v = 0.f;
                    for (int j = lane; j < I; j += 32) v += a.x[n*I+j] * a.p[o*I+j];
                    v = warpSum(v);
                    if (!lane) logits[o] = v + (Bias ? a.p[I*O+o] : 0.f);
                }
                __syncthreads();
                if (t < 32) {
                    int label = a.skip ? ((int*)a.skip)[n] : 0, prediction = 0;
                    float peak = logits[0];
                    #pragma unroll
                    for (int j = 1; j < O; ++j) {
                        if (logits[j] > peak) { peak = logits[j]; prediction = j; }
                        if (!a.skip && a.aux[n*O+j] > a.aux[n*O+label]) label = j;
                    }
                    float z = t < O ? logits[t]-peak : 0.f;
                    float e = t < O ? expf(z) : 0.f;
                    float denom = warpSum(e);
                    denom = __shfl_sync(0xffffffff, denom, 0);
                    float target = a.skip ? float(t == label) : (t < O ? a.aux[n*O+t] : 0.f);
                    float loss = warpSum(target*(logf(denom)-z));
                    if (!t) { a.dskip[2*n] = loss; a.dskip[2*n+1] = prediction != label; }
                    if (t < O) a.dy[n*O+t] = grad[t] = (e/denom-target)/a.n;
                }
                __syncthreads();
                for (int j = t; j < I; j += 256) {
                    float dx = 0.f;
                    #pragma unroll
                    for (int o = 0; o < O; ++o) dx += grad[o] * a.p[o*I+j];
                    put<Add>(a.dx, n*I+j, dx);
                }
            }
            static __device__ void forward(Args a) {
                int i = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
                if (i >= a.count) return;
                float v = 0.f;
                for (int j = lane; j < I; j += 32) v += a.x[i/O*I+j] * a.p[i%O*I+j];
                v = warpSum(v);
                if (!lane) a.y[i] = v + (Bias ? a.p[I*O+i%O] : 0.f);
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i >= a.n*I) return;
                float dx = 0.f;
                for (int o = 0; o < O; ++o) dx += a.dy[i/I*O+o] * a.p[o*I+i%I];
                put<Add>(a.dx, i, dx);
            }
            static __device__ void weights(Args a) {
                int i = index();
                if (i >= I*O+Bias*O) return;
                bool bias = i >= I*O;
                int o = bias ? i-I*O : i/I;
                float dw = 0.f;
                #pragma unroll 4
                for (int n = 0; n < a.n; ++n)
                    dw += a.dy[n*O+o] * (bias ? 1.f : a.x[n*I+i%I]);
                a.dp[i] = dw;
            }
        };

        template<int H, int W, int KH, int KW, bool Max, bool Add> struct Pool {
            static constexpr int Y = H/KH, X = W/KW;
            static __device__ void forward(Args a) {
                int i = index();
                if (i >= a.count) return;
                int base = (i/(Y*X)*H+i/X%Y*KH)*W+i%X*KW, arg = base;
                float v = Max ? float(a.x[base]) : 0.f;
                for (int k = 0; k < KH*KW; ++k) {
                    int j = base+k/KW*W+k%KW;
                    if (!Max) v += a.x[j];
                    else if (a.x[j] > v) { v = a.x[j]; arg = j; }
                }
                if (Max && a.training) ((int*)a.aux)[i] = arg;
                a.y[i] = Max ? v : v/(KH*KW);
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i >= a.count/(X*Y)*(H*W)) return;
                int y = i/W%H/KH, x = i%W/KW;
                int j = (i/(H*W)*Y+y)*X+x;
                float dx = 0.f;
                if (y < Y && x < X)
                    dx = Max ? (((int*)a.aux)[j] == i ? a.dy[j] : 0.f) : a.dy[j]/(KH*KW);
                put<Add>(a.dx, i, dx);
            }
        };

        template<int H, int W, int K, int S, int Pad, bool Add> struct OverlappingMax {
            static constexpr int Y = (H+2*Pad-K)/S+1, X = (W+2*Pad-K)/S+1;
            static __device__ void forward(Args a) {
                int i = index();
                if (i >= a.count) return;
                int y = i/X%Y*S-Pad, x = i%X*S-Pad, plane = i/(Y*X)*H*W;
                float v = -__int_as_float(0x7f800000);
                int arg = -1;
                for (int r = max(0,y); r < min(H,y+K); ++r)
                    for (int c = max(0,x); c < min(W,x+K); ++c) {
                        int j = plane+r*W+c;
                        if (arg < 0 || a.x[j] > v) { v = a.x[j]; arg = j; }
                    }
                if (a.training) ((int*)a.aux)[i] = arg;
                a.y[i] = v;
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i >= a.count/(Y*X)*H*W) return;
                int y = i/W%H+Pad, x = i%W+Pad, plane = i/(H*W)*Y*X;
                float dx = 0.f;
                for (int r = (max(0,y-K+1)+S-1)/S; r <= min(Y-1,y/S); ++r)
                    for (int c = (max(0,x-K+1)+S-1)/S; c <= min(X-1,x/S); ++c) {
                        int j = plane+r*X+c;
                        if (((int*)a.aux)[j] == i) dx += a.dy[j];
                    }
                put<Add>(a.dx, i, dx);
            }
        };

        template<int H, int W, bool Add> struct Blur {
            template<typename T> static __device__ float blurred(const T* input, int i) {
                int y = i/W%H, x = i%W;
                float sum = 0.f;
                #pragma unroll
                for (int dy = -1; dy <= 1; ++dy)
                    #pragma unroll
                    for (int dx = -1; dx <= 1; ++dx)
                        if (unsigned(y+dy) < H && unsigned(x+dx) < W)
                            sum += float(input[i+dy*W+dx])*(2-abs(dy))*(2-abs(dx));
                return sum*.0625f;
            }
            static __device__ void forward(Args a) {
                int i = index();
                if (i < a.count) a.y[i] = blurred(a.x, i);
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i < a.count) put<Add>(a.dx, i, blurred(a.dy, i));
            }
        };

        template<int Left, int Right, bool Acc, bool AccSkip> struct Concat {
            static __device__ void forward(Args a) {
                int i = index();
                if (i >= a.count) return;
                int n = i/(Left+Right), j = i%(Left+Right);
                a.y[i] = j < Left ? a.x[n*Left+j] : a.skip[n*Right+(j-Left)];
            }
            static __device__ void backward(Args a) {
                constexpr int Width = Left > Right ? Left : Right;
                int i = index();
                if (i >= a.n*Width) return;
                int n = i/Width, j = i%Width, offset = n*(Left+Right);
                // One thread owns both writes if a branch appears twice. Match the plan's writer order.
                if (j < Right) put<AccSkip>(a.dskip, n*Right+j, a.dy[offset+Left+j]);
                if (j < Left) put<Acc>(a.dx, n*Left+j, a.dy[offset+j]);
            }
        };

        enum Op { Identity, ReLU, Swish, Sigmoid, Dropout, Add, Gelu };
        template<Op Kind> __device__ float activate(float x) {
            if constexpr (Kind == ReLU) return fmaxf(0.f, x);
            if constexpr (Kind == Swish) return x/(1.f+expf(-x));
            if constexpr (Kind == Sigmoid) return 1.f/(1.f+expf(-x));
            if constexpr (Kind == Gelu) return .5f*x*erfcf(-.7071067811865475f*x);
            return x;
        }
        template<Op Kind> __device__ float derivative(float x, float y) {
            if constexpr (Kind == ReLU) return y > 0.f;
            if constexpr (Kind == Swish) {
                float s = 1.f/(1.f+expf(-x));
                return s + y*(1.f-s);
            }
            if constexpr (Kind == Sigmoid) return y*(1.f-y);
            if constexpr (Kind == Gelu) return .5f*erfcf(-.7071067811865475f*x)
                + .3989422804014327f*x*expf(-.5f*x*x);
            return 1.f;
        }
        template<Op Kind, bool Acc, bool AccSkip> struct Point {
            // Counter-based mask: backward recomputes the same decision without another tensor.
            static __device__ float mask(Args a, unsigned i) {
                if (!a.training) return 1.f;
                unsigned x = i + a.control->seed * 0x9e3779b9u + a.salt * 0x85ebca6bu;
                x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
                return (x >> 8) * 0x1p-24f >= a.rate ? 1.f/(1.f-a.rate) : 0.f;
            }
            static __device__ void forward(Args a) {
                int i = index();
                if (i >= a.count) return;
                float x = a.x[i];
                if constexpr (Kind == Dropout) a.y[i] = x * mask(a, i);
                else if constexpr (Kind == Add) a.y[i] = x + a.skip[i];
                else a.y[i] = activate<Kind>(x);
            }
            static __device__ void backward(Args a) {
                int i = index();
                if (i >= a.count) return;
                float g = a.dy[i];
                if constexpr (Kind == Dropout) g *= mask(a, i);
                else if constexpr (Kind == Add) put<AccSkip>(a.dskip, i, g);
                else g *= derivative<Kind>(a.x[i], VISION_PRECISION ? activate<Kind>(a.x[i]) : float(a.y[i]));
                put<Acc>(a.dx, i, g);
            }
        };

        template<int C, int Area, int Tile, unsigned Epsilon, bool Add, Op Activation> struct Norm {
            static __device__ int pos(int c, int j) { return (j/Area*C+c)*Area+j%Area; }
            static __device__ int tileEnd(Args a, int begin) { return begin+min(Tile, a.n*Area-begin); }
            static __device__ float inverseStdDev(float variance) { return rsqrtf(variance+__uint_as_float(Epsilon)); }
            static __device__ float2 moments(Args a, int c, int begin, int end) {
                float s = 0.f;
                #pragma unroll 4
                for (int j = begin+threadIdx.x; j < end; j += 256) s += a.x[pos(c, j)];
                float mean = sum(s)/(end-begin);
                s = 0.f;
                #pragma unroll 4
                for (int j = begin+threadIdx.x; j < end; j += 256) {
                    float d = a.x[pos(c, j)]-mean;
                    s += d*d;
                }
                return make_float2(mean, sum(s));
            }
            static __device__ void saveStats(Args a, int c, float mean, float var, float inv) {
                if (!threadIdx.x) {
                    a.aux[c] += a.rate*(mean-a.aux[c]);
                    a.aux[C+c] += a.rate*(var-a.aux[C+c]);
                    a.aux[2*C+c] = mean;
                    a.aux[3*C+c] = inv;
                }
            }
            static __device__ void apply(Args a, int c, int begin, int end, float mean, float inv) {
                float scale = a.p[c]*inv, bias = a.p[C+c];
                #pragma unroll 4
                for (int j = begin+threadIdx.x; j < end; j += 256) {
                    int i = pos(c, j);
                    a.y[i] = activate<Activation>((a.x[i]-mean)*scale+bias);
                }
            }
            static __device__ float2 gradient(Args a, int c, int begin, int end) {
                float mean = a.aux[2*C+c], inv = a.aux[3*C+c], dg = 0.f, db = 0.f;
                float scale = a.p[c]*inv, bias = a.p[C+c];
                #pragma unroll 4
                for (int j = begin+threadIdx.x; j < end; j += 256) {
                    int i = pos(c, j);
                    float g = a.dy[i];
                    if constexpr (Activation != Identity) {
                        float z = (a.x[i]-mean)*scale+bias;
                        // All consumers have contributed. Reuse this adjoint for the second pass.
                        g = __fmul_rn(g, derivative<Activation>(z,
                            VISION_PRECISION ? activate<Activation>(z) : float(a.y[i])));
                        a.dy[i] = g;
                    }
                    dg += g*(a.x[i]-mean)*inv;
                    db += g;
                }
                float dGamma = sum(dg), dBeta = sum(db);
                return make_float2(dGamma, dBeta);
            }
            static __device__ void propagate(Args a, int c, int begin, int end, float dg, float db) {
                int m = a.n*Area;
                float mean = a.aux[2*C+c], inv = a.aux[3*C+c], scale = a.p[c]*inv;
                #pragma unroll 4
                for (int j = begin+threadIdx.x; j < end; j += 256) {
                    int i = pos(c, j);
                    float dx = scale*(a.dy[i]-(db+(a.x[i]-mean)*inv*dg)/m);
                    put<Add>(a.dx, i, dx);
                }
            }
            static __device__ void forward(Args a) {
                int c = blockIdx.x, m = a.n*Area;
                float mean = a.aux[c], inv;
                if (a.training) {
                    float2 stats = moments(a, c, 0, m);
                    mean = stats.x;
                    float var = stats.y/m;
                    inv = inverseStdDev(var);
                    saveStats(a, c, mean, var, inv);
                } else {
                    inv = inverseStdDev(a.aux[C+c]);
                }
                apply(a, c, 0, m, mean, inv);
            }
            static __device__ void backward(Args a) {
                int c = blockIdx.x, m = a.n*Area;
                float2 g = gradient(a, c, 0, m);
                if (!threadIdx.x) { a.dp[c] = g.x; a.dp[C+c] = g.y; }
                propagate(a, c, 0, m, g.x, g.y);
            }
            static __device__ void forwardPartial(Args a) {
                int c = blockIdx.x/a.count, begin = blockIdx.x%a.count*Tile;
                float2 stats = moments(a, c, begin, tileEnd(a, begin));
                if (!threadIdx.x) ((float2*)a.scratch)[blockIdx.x] = stats;
            }
            static __device__ void forwardStats(Args a) {
                int c = blockIdx.x, m = a.n*Area;
                const float2 *partial = (const float2*)a.scratch+c*a.count;
                float s = 0.f;
                for (int t = threadIdx.x; t < a.count; t += 256) s += partial[t].x*min(Tile, m-t*Tile);
                float mean = sum(s)/m;
                // Merge centered moments in a fixed order, including the shorter final tile.
                s = 0.f;
                for (int t = threadIdx.x; t < a.count; t += 256) {
                    float2 p = partial[t];
                    float d = p.x-mean;
                    s += p.y+d*d*min(Tile, m-t*Tile);
                }
                float var = sum(s)/m;
                saveStats(a, c, mean, var, inverseStdDev(var));
            }
            static __device__ void forwardApply(Args a) {
                int c = blockIdx.x/a.count, begin = blockIdx.x%a.count*Tile;
                apply(a, c, begin, tileEnd(a, begin), a.aux[2*C+c], a.aux[3*C+c]);
            }
            static __device__ void backwardPartial(Args a) {
                int c = blockIdx.x/a.count, begin = blockIdx.x%a.count*Tile;
                float2 g = gradient(a, c, begin, tileEnd(a, begin));
                if (!threadIdx.x) ((float2*)a.scratch)[blockIdx.x] = g;
            }
            static __device__ void backwardStats(Args a) {
                int c = blockIdx.x;
                const float2 *partial = (const float2*)a.scratch+c*a.count;
                float dg = 0.f, db = 0.f;
                for (int t = threadIdx.x; t < a.count; t += 256) {
                    float2 p = partial[t];
                    dg += p.x;
                    db += p.y;
                }
                dg = sum(dg);
                db = sum(db);
                if (!threadIdx.x) { a.dp[c] = dg; a.dp[C+c] = db; }
            }
            static __device__ void backwardApply(Args a) {
                int c = blockIdx.x/a.count, begin = blockIdx.x%a.count*Tile;
                propagate(a, c, begin, tileEnd(a, begin), a.dp[c], a.dp[C+c]);
            }
        };

        struct Transform { int x, y, flip; };
        __device__ int reflect(int x, int size) {
            return x < 0 ? -x : (x < size ? x : 2*(size-1)-x);
        }
        template<int C, int H, int W> __device__ void decodeImpl(Args a) {
            constexpr int Area = H*W, Size = C*Area;
            int i = index();
            if (i >= a.count) return;
            if (i == 0 && a.control) *(Control*)a.p = *a.control;
            auto bytes = (const unsigned char*)a.x;
            int j = i;
            if (a.control && a.control->augment) {
                auto transform = ((const Transform*)bytes)[i/Size];
                bytes += a.n*sizeof(Transform);
                int x = transform.flip ? W-1-i%W : i%W;
                int y = i/W%H;
                j = i/Area*Area + reflect(y+transform.y, H)*W + reflect(x+transform.x, W);
            }
            if (a.salt == 1) {
                constexpr int stride = (Size-1)/8+1;
                int bit = Size%8 == 0 ? j : j%Size;
                int offset = Size%8 == 0 ? 0 : j/Size*stride;
                a.y[i] = (bytes[offset+bit/8] >> (bit%8)) & 1;
                return;
            }
            if constexpr (C == 3) {
                if (a.salt == 3) j = j/Size*Size + j%Area*3 + j/Area%3;
                if (a.salt == 4) {
                    int c = j/Area%3;
                    const float mean[] = {.485f, .456f, .406f};
                    const float std[] = {.229f, .224f, .225f};
                    int bgr = j/Size*Size + j%Area*3 + 2-c;
                    a.y[i] = (bytes[bgr]*(1.f/255.f)-mean[c])/std[c];
                    return;
                }
            }
            a.y[i] = bytes[j]*(1.f/255.f);
        }
        enum Loss { CrossEntropy, MeanSquaredError, MeanAbsoluteError };
        // One warp per image keeps wide class rows coalesced without materializing one-hot targets.
        template<int O> __device__ void sparseObjective(Args a) {
            int n = index()/32, lane = threadIdx.x%32;
            if (n >= a.n) return;
            int label = ((const int*)a.skip)[n];
            const Feature *row = a.y+n*O;
            float peak = row[lane];
            for (int j = lane+32; j < O; j += 32) peak = fmaxf(peak, row[j]);
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            int prediction = O;
            float denom = 0.f, sumLogits = 0.f;
            for (int j = lane; j < O; j += 32) {
                if (row[j] == peak) prediction = min(prediction, j);
                denom += expf(row[j]-peak);
                if (a.rate != 0.f) sumLogits += row[j]-peak;
            }
            for (int d = 16; d; d >>= 1) prediction = min(prediction, __shfl_down_sync(0xffffffff, prediction, d));
            denom = warpSum(denom);
            denom = __shfl_sync(0xffffffff, denom, 0);
            if (a.rate != 0.f) sumLogits = warpSum(sumLogits);
            float uniform = a.rate/O, scale = a.scratch ? a.scratch[0] : 1.f;
            if (!lane) {
                a.p[2*n] = logf(denom)-(1.f-a.rate)*(row[label]-peak)-uniform*sumLogits;
                a.p[2*n+1] = prediction != label;
            }
            for (int j = lane; j < O; j += 32) {
                float target = uniform + (1.f-a.rate)*float(j == label);
                a.dy[n*O+j] = (expf(row[j]-peak)/denom-target)*scale/a.n;
            }
        }
        template<int O, Loss Kind> __device__ void objectiveImpl(Args a) {
            if constexpr (Kind == CrossEntropy && O > 32) {
                if (a.skip) { sparseObjective<O>(a); return; }
            }
            int n = index();
            if (n >= a.n) return;
            auto targets = (const float*)a.x;
            int start = n*O, prediction = 0, label = 0;
            float loss = 0.f, error = 0.f, denom = 0.f, maxLogit = a.y[start];
            for (int j = 0; j < O; ++j) {
                int i = start+j;
                if (a.y[i] > maxLogit) { prediction = j; maxLogit = a.y[i]; }
                if (!a.skip && targets[i] > targets[start+label]) label = j;
                if (Kind != CrossEntropy) denom += a.aux[i];
            }
            if (Kind == CrossEntropy) {
                if (a.skip) label = ((int*)a.skip)[n];
                for (int j = 0; j < O; ++j) denom += expf(a.y[start+j]-maxLogit);
                error = prediction != label;
            }
            for (int j = 0; j < O; ++j) {
                int i = start+j;
                float g;
                if (Kind == CrossEntropy) {
                    float z = a.y[i]-maxLogit;
                    float target = a.skip ? float(j == label) : targets[i];
                    target = (1.f-a.rate)*target+a.rate/O;
                    loss += target*(logf(denom)-z);
                    g = expf(z)/denom-target;
                } else {
                    float weight = a.aux[i]/denom;
                    float d = weight == 0.f ? 0.f : a.y[i]-targets[i];
                    error += weight*fabsf(d);
                    loss += weight*(Kind == MeanSquaredError ? d*d : fabsf(d));
                    g = weight*(Kind == MeanSquaredError ? 2.f*d : float((d>0.f)-(d<0.f)));
                }
                a.dy[i] = g*(a.scratch ? a.scratch[0] : 1.f)/a.n;
            }
            a.p[2*n] = loss;
            a.p[2*n+1] = error;
        }

        __device__ void adamW(Args a, float blend2, float epsilon) {
            int i = index();
            if (i >= a.count) return;
            Control c = *a.control;
            float g = a.dp[i];
            float &m = a.aux[i], &v = a.aux[a.count+i];
            m += c.coefficient*(g-m);
            v += blend2*(g*g-v);
            a.p[i] -= c.rate*(m*c.correction1/(sqrtf(v*c.correction2)+epsilon) + c.decay*a.p[i]);
        }

        template<bool Velocity, bool Nesterov> __device__ void sgd(Args a) {
            int i = index();
            if (i >= a.count) return;
            Control c = *a.control;
            if (a.scratch && a.scratch[2] != 0.f) return;
            float g = a.dp[i]/(a.scratch ? a.scratch[0] : 1.f) + (a.training ? 0.f : c.decay*a.p[i]);
            if constexpr (Velocity) {
                float velocity = c.coefficient*a.aux[i] + g;
                a.aux[i] = velocity;
                g = Nesterov ? g + c.coefficient*velocity : velocity;
            }
            a.p[i] -= c.rate*g;
        }

        __device__ void checkScale(Args a) {
            int i = index();
            if (i < a.count && !isfinite(a.dp[i]))
                atomicExch((int*)(a.scratch+2), __float_as_int(1.f));
        }

        __device__ void updateScale(Args a) {
            if (index() != 0) return;
            if (a.scratch[2] != 0.f) {
                a.scratch[0] = fmaxf(a.scratch[0]*.5f, 0x1p-126f);
                a.scratch[1] = 0.f;
            } else if (++a.scratch[1] == 2000.f) {
                if (isfinite(a.scratch[0]*2.f)) a.scratch[0] *= 2.f;
                a.scratch[1] = 0.f;
            }
            a.scratch[2] = 0.f;
        }
        """;
}
