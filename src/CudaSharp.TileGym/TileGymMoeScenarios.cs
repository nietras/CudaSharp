using System.Collections.Generic;
using CudaSharp.TileGym;
using static CudaSharp.nvcuda;

namespace CudaSharp.Tester;

static class TileGymMoeScenarios
{
    const string Header = "moe_align_block.cuh";
    static readonly TileCppGrid Single = new(1);

    public static IEnumerable<TileGymBenchmark> Create(TileGymRuntime runtime, TileGymOptions options)
    {
        yield return Alignment();
        yield return Generic();
        yield return Fp8(fc1: true);
        yield return Fp8(fc1: false);
    }

    static TileGymBenchmark Alignment()
    {
        const int experts = 4, numel = 8, tokensPerThread = 2;
        const string shape = "tokens=8,experts=4";
        var grid = new TileCppGrid(experts);
        var s1 = TileGymKernel.Fixed(Header, "moe_align_block_size_stage1", "int, 1, 4, 2, 4, 8, 2",
            "const int*, int*, int, int", grid, "BLOCK_SIZE=1");
        var s2 = TileGymKernel.Fixed(Header, "moe_align_block_size_stage2", "int, 4, 4, 4",
            "int*", grid, "PADDED_PROGRAMS=4");
        var s3 = TileGymKernel.Fixed(Header, "moe_align_block_size_stage3", "int, 4, 4, 4",
            "int*, int*, const int*, int*", Single, "BLOCK_SIZE=4");
        var s4 = TileGymKernel.Fixed(Header, "moe_align_block_size_stage4", "int, 4, 4, 2, 4, 8, 2",
            "const int*, int*, int*, int*, const int*, int, int", grid, "BLOCK_SIZE=4");
        return new([s1, s2, s3, s4], (runtime, report) =>
        {
            var ids = new[] { 2, 0, 2, 1, 3, 2, 0, 1 };
            using var top = runtime.Allocate<int>(numel);
            using var counts = runtime.Allocate<int>((experts + 1) * experts);
            using var cumsum = runtime.Allocate<int>(experts + 1);
            using var total = runtime.Allocate<int>(1);
            using var max = runtime.Allocate<int>(1);
            using var sorted = runtime.Allocate<int>(16);
            using var expertIds = runtime.Allocate<int>(4);
            top.CopyFrom(ids);
            // Stage 1 overwrites the count rows but leaves the leading sentinel row untouched.
            counts.Clear();
            cumsum.Clear();
            sorted.CopyFrom([8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]);
            void Stage1(CUfunction function, TileCppGrid grid)
            {
                cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream,
                    top.Pointer, counts.Pointer, numel, tokensPerThread).Ok();
            }
            void Stage2(CUfunction function, TileCppGrid grid) =>
                cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream, counts.Pointer).Ok();
            void Stage3(CUfunction function, TileCppGrid grid) =>
                cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream,
                    total.Pointer, max.Pointer, counts.Pointer, cumsum.Pointer).Ok();
            void Stage4(CUfunction function, TileCppGrid grid) =>
                cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream,
                    top.Pointer, sorted.Pointer, expertIds.Pointer, counts.Pointer, cumsum.Pointer,
                    numel, tokensPerThread).Ok();
            void Validate()
            {
                var cs = cumsum.CopyToHost();
                if (!cs.AsSpan().SequenceEqual([0, 4, 8, 12, 16]))
                {
                    throw new InvalidOperationException("MoE alignment cumsum validation failed.");
                }
                var totalHost = total.CopyToHost();
                var maxHost = max.CopyToHost();
                if (totalHost[0] != 16 || maxHost[0] != 3)
                {
                    throw new InvalidOperationException("MoE alignment totals validation failed.");
                }
                var actual = sorted.CopyToHost();
                int[] expected = [1, 6, 8, 8, 3, 7, 8, 8, 0, 2, 5, 8, 4, 8, 8, 8];
                if (!actual.AsSpan().SequenceEqual(expected))
                {
                    throw new InvalidOperationException("MoE sorted-token validation failed.");
                }
                var actualExperts = expertIds.CopyToHost();
                if (!actualExperts.AsSpan().SequenceEqual([0, 1, 2, 3]))
                {
                    throw new InvalidOperationException("MoE expert-block validation failed.");
                }
            }

            var run1 = runtime.Run(s1, Stage1);
            runtime.Launch(s1, Stage1);
            runtime.Synchronize();
            var run2 = runtime.Run(s2, Stage2);
            runtime.Launch(s1, Stage1);
            runtime.Launch(s2, Stage2);
            runtime.Synchronize();
            var run3 = runtime.Run(s3, Stage3);
            runtime.Launch(s1, Stage1);
            runtime.Launch(s2, Stage2);
            runtime.Launch(s3, Stage3);
            runtime.Synchronize();
            var run4 = runtime.Run(s4, Stage4, Validate, options: new(SingleLaunch: true));
            report.Add("moe-align", shape, top.ByteLength + counts.ByteLength, run1);
            report.Add("moe-align", shape, counts.ByteLength, run2);
            report.Add("moe-align", shape, counts.ByteLength + cumsum.ByteLength, run3);
            report.Add("moe-align", shape, top.ByteLength + sorted.ByteLength + expertIds.ByteLength, run4);
        });
    }

    static unsafe TileGymBenchmark Generic()
    {
        const int m = 8, n = 16, kdim = 16, experts = 4, blockM = 4;
        const string name = "fused_moe_kernel";
        int[] tokenExperts = [2, 0, 2, 1, 3, 2, 0, 1];
        var routing = new RoutingPlan(tokenExperts, experts, blockM);
        var kernel = TileGymKernel.Fixed("moe.cuh", name,
            $"float, float, float, {blockM}, {n}, {kdim}, 8, true, false, {n}, {kdim}, {n}, {kdim}, 1, " +
            $"{kdim}, 1, {n * kdim}, 1, {kdim}, {n}, 1, 0, 0, 0, 0, 0, {routing.EM}",
            "const float*, const float*, float*, const float*, const float*, const float*, " +
            "const int*, const int*, const int*, int", new TileCppGrid(checked((uint)routing.Grid)));
        return new(kernel, (runtime, report) =>
        {
            using var a = runtime.Allocate<float>(m * kdim);
            using var b = runtime.Allocate<float>(experts * n * kdim);
            using var c = runtime.Allocate<float>(m * n);
            using var routingBuffers = new Routing(runtime, routing);
            var ha = Values(a.Length, .03f);
            var hb = Values(b.Length, .02f);
            var routeWeights = new float[m];
            for (var row = 0; row < m; row++)
            {
                routeWeights[row] = .5f + row * .1f;
            }
            routingBuffers.Weights.CopyFrom(routeWeights);
            a.CopyFrom(ha);
            b.CopyFrom(hb);
            void Launch(CUfunction function, TileCppGrid grid)
            {
                var pa = a.Pointer;
                var pb = b.Pointer;
                var pc = c.Pointer;
                var nil = IntPtr.Zero;
                var pw = routingBuffers.Weights.Pointer;
                var ps = routingBuffers.Sorted.Pointer;
                var pe = routingBuffers.Experts.Pointer;
                var pp = routingBuffers.Padded.Pointer;
                var valid = m;
                var args = stackalloc void*[] { &pa, &pb, &pc, &nil, &nil, &pw, &ps, &pe, &pp, &valid };
                cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream, args, null).Ok();
            }
            var expected = new float[m * n];
            for (var row = 0; row < m; row++)
            {
                var expert = tokenExperts[row];
                for (var col = 0; col < n; col++)
                {
                    for (var x = 0; x < kdim; x++)
                    {
                        expected[row * n + col] += ha[row * kdim + x] * hb[expert * n * kdim + col * kdim + x];
                    }
                    expected[row * n + col] *= routeWeights[row];
                }
            }
            var run = runtime.Run(kernel, Launch, () => c.Validate(expected, name, 2e-3f, 2e-3f));
            report.Add("moe", $"M={m},N={n},K={kdim},E={experts}",
                a.ByteLength + b.ByteLength + c.ByteLength + routingBuffers.ByteLength, run);
        });
    }

    static unsafe TileGymBenchmark Fp8(bool fc1)
    {
        const int m = 16, n = 16, kdim = 16, blockM = 16;
        var name = fc1 ? "fused_moe_fc1_layer_kernel" : "fused_moe_fc2_layer_kernel";
        var routingPlan = new RoutingPlan(new int[m], 1, blockM);
        var signature = fc1
            ? "const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, float*, " +
                "const float*, const float*, const float*, const float*, const int*, const int*, const int*, " +
                IntegerParameters(26)
            : "const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, float*, const float*, const float*, " +
                "const float*, const int*, const int*, const int*, " + IntegerParameters(20);
        var kernel = TileGymKernel.Fixed("moe.cuh", name,
            "float, __nv_fp8_e4m3, 16, 16, 16, 1, false", signature,
            new TileCppGrid(checked((uint)routingPlan.Grid)), "E4M3-one-inputs,unit-scales");
        return new(kernel, (runtime, report) =>
        {
            using var a = runtime.Allocate<byte>(m * kdim);
            using var b1 = runtime.Allocate<byte>(n * kdim);
            using var b2 = fc1 ? runtime.Allocate<byte>(n * kdim) : null;
            using var c = runtime.Allocate<float>(m * n);
            using var scaleA = runtime.Allocate<float>(m);
            using var scaleB1 = runtime.Allocate<float>(1);
            using var scaleB2 = fc1 ? runtime.Allocate<float>(1) : null;
            using var routing = new Routing(runtime, routingPlan);
            var fp8Ones = new byte[m * kdim];
            Array.Fill(fp8Ones, (byte)0x38);
            a.CopyFrom(fp8Ones);
            var fp8Weights = new byte[n * kdim];
            Array.Fill(fp8Weights, (byte)0x38);
            b1.CopyFrom(fp8Weights);
            b2?.CopyFrom(fp8Weights);
            var scaleAValues = new float[m];
            Array.Fill(scaleAValues, 1f);
            scaleA.CopyFrom(scaleAValues);
            scaleB1.CopyFrom([1f]);
            scaleB2?.CopyFrom([1f]);
            void Launch(CUfunction function, TileCppGrid grid)
            {
                var pa = a.Pointer;
                var pb1 = b1.Pointer;
                var pb2 = b2?.Pointer ?? default;
                var pc = c.Pointer;
                var psa = scaleA.Pointer;
                var psb1 = scaleB1.Pointer;
                var psb2 = scaleB2?.Pointer ?? default;
                var pw = routing.Weights.Pointer;
                var ps = routing.Sorted.Pointer;
                var pe = routing.Experts.Pointer;
                var pp = routing.Padded.Pointer;
                var M = m;
                var N = n;
                var K = kdim;
                var EM = routingPlan.EM;
                var valid = m;
                var strideAm = kdim;
                var strideAk = 1;
                var strideBe = n * kdim;
                var strideBk = 1;
                var strideBn = kdim;
                var strideCm = n;
                var strideCn = 1;
                var strideAsm = 1;
                var strideAsk = 1;
                var strideBse = 1;
                var strideBsk = 1;
                var strideBsn = 1;
                var groupN = n;
                var groupK = kdim;
                var topK = 1;
                if (fc1)
                {
                    var args = stackalloc void*[]
                    {
                        &pa, &pb1, &pb2, &pc, &psa, &psb1, &psb2, &pw, &ps, &pe, &pp,
                        &M, &N, &K, &EM, &valid, &strideAm, &strideAk, &strideBe, &strideBk, &strideBn,
                        &strideBe, &strideBk, &strideBn, &strideCm, &strideCn, &strideAsm, &strideAsk,
                        &strideBse, &strideBsk, &strideBsn, &strideBse, &strideBsk, &strideBsn,
                        &groupN, &groupK, &topK
                    };
                    cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream, args, null).Ok();
                }
                else
                {
                    var args = stackalloc void*[]
                    {
                        &pa, &pb1, &pc, &psa, &psb1, &pw, &ps, &pe, &pp, &M, &N, &K, &EM, &valid,
                        &strideAm, &strideAk, &strideBe, &strideBk, &strideBn, &strideCm, &strideCn,
                        &strideAsm, &strideAsk, &strideBse, &strideBsk, &strideBsn, &groupN, &groupK, &topK
                    };
                    cuLaunchKernel(function, grid.X, grid.Y, grid.Z, 1, 1, 1, 0, runtime.Stream, args, null).Ok();
                }
            }
            var expected = new float[c.Length];
            Array.Fill(expected, fc1 ? 16f * (16f / (1f + MathF.Exp(-16f))) : 16f);
            var run = runtime.Run(kernel, Launch, () => c.Validate(expected, name, 2e-3f, 2e-3f));
            report.Add("moe-fp8", $"M={m},N={n},K={kdim},E=1",
                a.ByteLength + b1.ByteLength + (b2?.ByteLength ?? 0) + c.ByteLength + routing.ByteLength, run);
        });
    }

    sealed record RoutingPlan(int[] TokenExperts, int NumExperts, int BlockSize)
    {
        public int EM => checked(TokenExperts.Length + NumExperts * (BlockSize - 1));
        public int Grid => CeilDiv(EM, BlockSize);
        public int PaddedTokens
        {
            get
            {
                var padded = 0;
                for (var expert = 0; expert < NumExperts; expert++)
                {
                    var count = 0;
                    foreach (var tokenExpert in TokenExperts)
                    {
                        if (tokenExpert == expert)
                        {
                            count++;
                        }
                    }
                    padded = checked(padded + CeilDiv(count, BlockSize) * BlockSize);
                }
                return padded;
            }
        }
    }

    sealed class Routing : IDisposable
    {
        public Routing(TileGymRuntime runtime, RoutingPlan plan)
        {
            Weights = runtime.Allocate<float>(plan.TokenExperts.Length);
            Sorted = runtime.Allocate<int>(plan.EM);
            Experts = runtime.Allocate<int>(plan.Grid);
            Padded = runtime.Allocate<int>(1);
            var weights = new float[plan.TokenExperts.Length];
            Array.Fill(weights, 1f);
            Weights.CopyFrom(weights);
            var sorted = new int[plan.EM];
            Array.Fill(sorted, plan.TokenExperts.Length);
            var expertIds = new int[plan.Grid];
            var block = 0;
            for (var expert = 0; expert < plan.NumExperts; expert++)
            {
                var count = 0;
                foreach (var tokenExpert in plan.TokenExperts)
                {
                    if (tokenExpert == expert)
                    {
                        count++;
                    }
                }
                var blocks = CeilDiv(count, plan.BlockSize);
                var tokenOffset = block * plan.BlockSize;
                for (var token = 0; token < plan.TokenExperts.Length; token++)
                {
                    if (plan.TokenExperts[token] == expert)
                    {
                        sorted[tokenOffset++] = token;
                    }
                }
                for (var blockInExpert = 0; blockInExpert < blocks; blockInExpert++)
                {
                    expertIds[block++] = expert;
                }
            }
            Sorted.CopyFrom(sorted);
            Experts.CopyFrom(expertIds);
            Padded.CopyFrom([plan.PaddedTokens]);
        }

        public CudaBuffer<float> Weights { get; }
        public CudaBuffer<int> Sorted { get; }
        public CudaBuffer<int> Experts { get; }
        public CudaBuffer<int> Padded { get; }
        public nuint ByteLength => Weights.ByteLength + Sorted.ByteLength + Experts.ByteLength + Padded.ByteLength;

        public void Dispose()
        {
            Weights.Dispose();
            Sorted.Dispose();
            Experts.Dispose();
            Padded.Dispose();
        }
    }

    static int CeilDiv(int value, int divisor) => value == 0 ? 0 : 1 + (value - 1) / divisor;

    static string IntegerParameters(int count)
    {
        var parameters = new string[count];
        Array.Fill(parameters, "int");
        return string.Join(", ", parameters);
    }

    static float[] Values(int count, float scale)
    {
        var values = new float[count];
        for (var i = 0; i < count; i++)
        {
            values[i] = (i % 17 - 8) * scale;
        }
        return values;
    }
}
