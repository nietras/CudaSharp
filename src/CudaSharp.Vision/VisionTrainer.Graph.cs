using System;
using static CudaSharp.Vision.VisionLayer;
using static CudaSharp.nvcuda;

namespace CudaSharp.Vision;

public sealed partial class VisionTrainer
{
    void Replay(Mode mode, int n)
    {
        cuCtxPushCurrent(_context).Ok();
        try
        {
            var graph = Graph(mode, n, default, -1);
            cuGraphLaunch(graph, _stream).Ok();
            cuStreamSynchronize(_stream).Ok();
        }
        finally
        {
            cuCtxPopCurrent(out _).Ok();
        }
    }

    CUgraphExec Graph(Mode mode, int n, ImageFormat format, int slot)
    {
        var key = (mode, n, format, slot);
        if (_graphs.TryGetValue(key, out var cached))
        {
            return cached;
        }
        cuStreamBeginCapture(_stream, CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).Ok();
        try
        {
            Record(mode, n, format, slot);
        }
        catch
        {
            if (cuStreamEndCapture(_stream, out var aborted).IsOk() && aborted != default)
            {
                cuGraphDestroy(aborted).Ok();
            }
            throw;
        }
        cuStreamEndCapture(_stream, out var graph).Ok();
        try
        {
            cuGraphInstantiate(out var exec, graph, out _, [], 0).Ok();
            _graphs.Add(key, exec);
            return exec;
        }
        finally
        {
            cuGraphDestroy(graph).Ok();
        }
    }

    void Record(Mode mode, int n, ImageFormat format, int slot)
    {
        var train = mode == Mode.Train;
        var classifier = train && _plan.FuseClassifier;
        CUdeviceptr sparse = default;
        var result = _hostResult;
        if (slot >= 0)
        {
            var buffer = _slots[slot];
            var decode = new Args
            {
                N = n,
                Count = n * InputSize,
                X = buffer.Device,
                Y = _args[0].Y,
                Salt = (int)format
            };
            if (mode == Mode.Predict)
            {
                var bytes = n * ImageDataset.EncodedSize(format, InputSize);
                cuMemcpyHtoDAsync_v2(buffer.Device, buffer.Host, (nuint)bytes, _stream).Ok();
            }
            else
            {
                // The transfer stream uploaded [control | labels | optional transforms | pixels].
                sparse = Offset(buffer.Device, ControlSize);
                result = buffer.Result;
                decode.X = Offset(sparse, n);
                decode.Control = buffer.Device;
                decode.P = _control;
            }
            Launch("decode", Blocks(decode.Count), decode);
        }
        else
        {
            cuMemcpyHtoDAsync_v2(_args[0].Y, _hostImages, (nuint)(n * InputSize) * (nuint)FeatureBytes, _stream).Ok();
            if (mode != Mode.Predict)
            {
                var labelCount = (_plan.Loss == VisionLoss.CrossEntropy ? 0 : _capacity * OutputSize) + n * OutputSize;
                cuMemcpyHtoDAsync_v2(_control, _hostLabels, Bytes(ControlSize + labelCount), _stream).Ok();
            }
        }
        if (_computeWeights != default)
        {
            var weights = new Args { Count = ParameterCount, P = _parameters, W = _computeWeights };
            Launch("cast_weights", Blocks(ParameterCount), weights);
        }
        for (var i = 0; i < _args.Length; ++i)
        {
            var step = _plan.Steps[i];
            ref var a = ref _args[i];
            a.Training = train ? 1 : 0;
            a.Count = n * step.Output.Elements;
            a.N = n;
            if (i == 0)
            {
                continue;
            }
            if (classifier && i == _args.Length - 1)
            {
                var head = a;
                head.Aux = _targets;
                head.Skip = sparse;
                head.DSkip = _metrics;
                Launch("classifier", n, head);
                continue;
            }
            if (train && LaunchSplitNorm(i, step, a, "nf"))
            {
                continue;
            }
            var blocks = step.Layer.Op switch
            {
                _ when step.Tensor => step.TensorForwardBlocks(n),
                Operation.BatchNorm => step.Layer.Channels,
                Operation.LayerNorm => step.TokenNormBlocks(n),
                Operation.Attention => step.AttentionBlocks(n),
                Operation.Dense => Blocks(a.Count, 8),
                Operation.Conv => Blocks(a.Count / step.OutputTile),
                _ => Blocks(a.Count)
            };
            Launch($"f{i}", blocks, a);
        }
        var output = _args[^1];
        if (mode == Mode.Predict)
        {
            cuMemcpyDtoHAsync_v2(_hostResult, output.Y, (nuint)output.Count * (nuint)FeatureBytes, _stream).Ok();
            return;
        }
        if (!classifier)
        {
            var blocks = slot >= 0 && OutputSize > 32 ? Blocks(n, 8) : Blocks(n);
            Launch("objective", blocks, new Args
            {
                N = n,
                X = _targets,
                Y = output.Y,
                DY = output.DY,
                P = _metrics,
                Aux = _mask,
                Skip = sparse,
                Rate = _numerics.LabelSmoothing,
                Scratch = train ? _lossScale : default
            });
        }
        if (train)
        {
            for (var i = _args.Length - 1; i > 0; --i)
            {
                var step = _plan.Steps[i];
                var l = step.Layer;
                var args = _args[i];
                if (step.PackAdjoints)
                {
                    // Both backward products share the packed gradients after the weight partials.
                    args.Aux = Offset(args.Scratch, step.TensorWeightScratch(n));
                    Launch("pack_adjoints", Blocks(args.Count), args);
                }
                var headHandled = classifier && i == _args.Length - 1;
                if (!headHandled && step.NeedsBackward && !LaunchSplitNorm(i, step, args, "nb"))
                {
                    var blocks = l.Op switch
                    {
                        _ when step.Tensor => step.TensorBackwardBlocks(n),
                        Operation.BatchNorm => l.Channels,
                        Operation.LayerNorm => step.TokenNormBlocks(n),
                        Operation.Attention => step.AttentionBlocks(n),
                        Operation.Concat => Blocks(Math.Max(_args[step.Source].Count, _args[step.Skip].Count)),
                        _ => Blocks(_args[step.Source].Count / step.InputTile)
                    };
                    Launch($"b{i}", blocks, args);
                    if (l.Op == Operation.Attention)
                    {
                        Launch($"kv{i}", blocks, args);
                    }
                }
                if (step.HasWeightKernel)
                {
                    var blocks = step.Tensor ? step.TensorWeightBlocks(n) :
                        l.Op switch
                        {
                            Operation.Conv => step.WeightBlocks,
                            Operation.LayerNorm => l.Channels,
                            _ => Blocks(l.ParameterCount)
                        };
                    Launch($"w{i}", blocks, args);
                    if (step.Tensor)
                    {
                        Launch($"dw{i}", Blocks(l.WeightCount) + l.ParameterCount - l.WeightCount, args);
                    }
                }
            }
            if (_lossScale != default)
            {
                Launch("scale_check", Blocks(ParameterCount), new Args
                {
                    Count = ParameterCount,
                    DP = _gradients,
                    Scratch = _lossScale
                });
            }
            if (_numerics.ExcludeBatchNormFromDecay)
            {
                var start = 0;
                foreach (var step in _plan.Steps)
                {
                    if (step.Layer.Op != Operation.BatchNorm)
                    {
                        continue;
                    }
                    Update(start, step.ParameterOffset - start);
                    Update(step.ParameterOffset, step.Layer.ParameterCount, skipDecay: true);
                    start = step.ParameterOffset + step.Layer.ParameterCount;
                }
                Update(start, ParameterCount - start);
            }
            else
            {
                Update(0, ParameterCount);
            }
            if (_lossScale != default)
            {
                Launch("scale_update", 1, new Args { Scratch = _lossScale });
            }
        }
        cuMemcpyDtoHAsync_v2(result, _metrics, Bytes(2 * n), _stream).Ok();

        void Update(int start, int count, bool skipDecay = false)
        {
            if (count != 0)
            {
                Launch("update", Blocks(count), new Args
                {
                    Count = count,
                    Control = _control,
                    P = Offset(_parameters, start),
                    DP = Offset(_gradients, start),
                    Aux = Offset(_optimizerState, start),
                    Scratch = _lossScale,
                    Training = skipDecay ? 1 : 0
                });
            }
        }

        bool LaunchSplitNorm(int i, VisionPlan.Step step, Args args, string prefix)
        {
            var tiles = step.Layer.Op == Operation.BatchNorm ? step.NormTiles(n) : 1;
            if (tiles == 1)
            {
                return false;
            }
            var channels = step.Layer.Channels;
            args.Count = tiles;
            Launch($"{prefix}_part{i}", channels * tiles, args);
            Launch($"{prefix}_stats{i}", channels, args);
            Launch($"{prefix}_apply{i}", channels * tiles, args);
            return true;
        }

        static int Blocks(int count, int width = 256) => 1 + (count - 1) / width;
        void Launch(string name, int blocks, Args args)
        {
            cuModuleGetFunction(out var kernel, _module, name).Ok();
            cuLaunchKernel(kernel, (uint)blocks, 1, 1, 256, 1, 1, 0, _stream, args).Ok();
        }
    }
}
