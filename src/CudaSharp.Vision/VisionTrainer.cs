using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using static CudaSharp.Vision.VisionLayer;
using static CudaSharp.nvcuda;
using static CudaSharp.nvrtc;

namespace CudaSharp.Vision;

/// <summary>Per-image objectives. Cross entropy takes a probability vector and unnormalized logits.</summary>
public enum VisionLoss
{
    CrossEntropy, MeanSquaredError, MeanAbsoluteError
}

/// <summary>Storage precision for feature maps and the operand format of eligible Tensor Core layers.</summary>
/// <remarks>Gradients, reductions, master weights and optimizer state remain FP32. Eligible dense
/// and ungrouped convolutions use 16-bit Tensor Core operands; other layers retain FP32 arithmetic.
/// Mixed precision requires CUDA compute capability 8.0 or later. FP16 does not use dynamic loss scaling. See
/// <see href="https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma"/>.</remarks>
public enum VisionPrecision
{
    /// <summary>32-bit floating-point feature maps and arithmetic.</summary>
    Float32,
    /// <summary>16-bit feature maps with an 8-bit exponent.</summary>
    BFloat16,
    /// <summary>16-bit feature maps with a 5-bit exponent.</summary>
    Float16
}

/// <summary>Contiguous NCHW images, sample-major target vectors and optional nonnegative target weights.</summary>
/// <remarks>Regression weights are normalized per sample. For classification, the mask weights the
/// target distribution before normalization, not the predicted logits. Samples with no remaining
/// target weight are omitted. Producers may reuse the memory when the consumer advances.</remarks>
public readonly record struct VisionBatch(ReadOnlyMemory<float> Images, ReadOnlyMemory<float> Targets,
    ReadOnlyMemory<float> Mask = default)
{
}

/// <summary>Mean loss and mean classification error (regression: mean absolute error) over labeled samples.</summary>
public readonly record struct VisionMetrics(int Samples, double Loss, double Error)
{
}

/// <summary>Training and optional held-out metrics for one completed epoch. Epochs are one-based
/// within a fit. Validation is default when no held-out split was supplied.</summary>
public readonly record struct VisionEpoch(int Epoch, VisionMetrics Training, VisionMetrics Validation)
{
    /// <summary>Whether this epoch was scored on a validation split.</summary>
    public bool HasValidation => Validation.Samples != 0;
}

/// <summary>Optional classifier training numerics. Defaults preserve the standard Vision trainer behavior.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html"/>.</remarks>
public readonly record struct VisionTrainingNumerics(
    float LabelSmoothing = 0, bool DynamicLossScaling = false, bool ExcludeBatchNormFromDecay = false,
    bool FanOutInitialization = false)
{
}

/// <summary>Single-caller trainer with reusable device buffers and shape-specialized CUDA graphs.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.
/// Supply the same preprocessing for training, prediction and ONNX inference.</remarks>
public sealed partial class VisionTrainer : IDisposable
{
    readonly VisionPlan _plan;
    readonly int _capacity;
    readonly CUcontext _context;
    readonly CUstream _stream;
    readonly CUmodule _module;
    readonly CUdeviceptr _parameters, _gradients, _optimizerState, _stats, _computeWeights, _scratch;
    readonly CUdeviceptr _control, _targets, _mask, _metrics;
    readonly CUdeviceptr _lossScale;
    readonly VisionTrainingNumerics _numerics;
    readonly IntPtr _hostLabels, _hostResult;
    IntPtr _hostImages;
    readonly Args[] _args;
    readonly Dictionary<(Mode Mode, int Count, ImageFormat Format, int Slot), CUgraphExec> _graphs = [];
    // Null while beta1 is constant: legacy checkpoints recover its product from the update count.
    double? _beta1Product;
    bool _disposed;

    enum Mode { Train, Evaluate, Predict }

    // Matches Control and Args in VisionKernels. Graphs capture pointers, never changing scalar values.
    [StructLayout(LayoutKind.Sequential)]
    readonly record struct Control(float Rate, float Decay, float Correction1, float Correction2,
        float Coefficient, int Seed, int Augment = 0)
    {
    }

    [StructLayout(LayoutKind.Sequential)]
    struct Args
    {
        public CUdeviceptr X, Y, DX, DY, P, DP, Aux, Skip, DSkip, Control, W, Scratch;
        public int N, Count;
        public float Rate;
        public int Salt, Training;
    }

    /// <summary>Compiles the network with default AdamW. Smaller batches are accepted without padding.</summary>
    public VisionTrainer(VisionLayer output, int batchSize, VisionLoss loss = VisionLoss.CrossEntropy,
        int seed = 42, int deviceOrdinal = 0, bool fuse = true)
        : this(output, batchSize, AdamW.Default, VisionPrecision.Float32, loss, seed, deviceOrdinal, fuse)
    {
    }

    /// <summary>Compiles the network with default AdamW and the specified feature precision.</summary>
    public VisionTrainer(VisionLayer output, int batchSize, VisionPrecision precision,
        VisionLoss loss = VisionLoss.CrossEntropy, int seed = 42, int deviceOrdinal = 0, bool fuse = true)
        : this(output, batchSize, AdamW.Default, precision, loss, seed, deviceOrdinal, fuse)
    {
    }

    /// <summary>Compiles the network and supplied optimizer into a single training graph for the CUDA device.</summary>
    public VisionTrainer(VisionLayer output, int batchSize, Optimizer optimizer, VisionLoss loss = VisionLoss.CrossEntropy,
        int seed = 42, int deviceOrdinal = 0, bool fuse = true)
        : this(output, batchSize, optimizer, VisionPrecision.Float32, loss, seed, deviceOrdinal, fuse)
    {
    }

    /// <summary>Compiles the network with the specified optimizer and feature precision.</summary>
    public VisionTrainer(VisionLayer output, int batchSize, Optimizer optimizer, VisionPrecision precision,
        VisionLoss loss = VisionLoss.CrossEntropy, int seed = 42, int deviceOrdinal = 0, bool fuse = true)
        : this(output, batchSize, optimizer, precision, default, loss, seed, deviceOrdinal, fuse)
    {
    }

    /// <summary>Compiles the network with explicit training numerics, optimizer and feature precision.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html"/>.</remarks>
    public VisionTrainer(VisionLayer output, int batchSize, Optimizer optimizer, VisionPrecision precision,
        VisionTrainingNumerics numerics, VisionLoss loss = VisionLoss.CrossEntropy,
        int seed = 42, int deviceOrdinal = 0, bool fuse = true)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        if (!Enum.IsDefined(loss) || (loss == VisionLoss.CrossEntropy && output.Elements < 2))
        {
            throw new ArgumentException("Classification requires at least two logits and a valid loss.", nameof(loss));
        }
        if (!(numerics.LabelSmoothing >= 0 && numerics.LabelSmoothing < 1) ||
            (numerics.LabelSmoothing != 0 && loss != VisionLoss.CrossEntropy) ||
            (numerics.DynamicLossScaling && precision != VisionPrecision.Float16) ||
            ((numerics.DynamicLossScaling || numerics.ExcludeBatchNormFromDecay) && optimizer is not Sgd))
        {
            throw new ArgumentException("Expected valid smoothing and compatible SGD/mixed-precision settings.", nameof(numerics));
        }
        _numerics = numerics;
        _plan = new(output, fuse, loss, optimizer, precision, numerics.LabelSmoothing == 0);
        _capacity = batchSize;
        Seed = seed;
        _args = new Args[_plan.Steps.Length];
        _ = checked(batchSize * InputSize);
        var targetCount = checked(batchSize * OutputSize);
        CuInit.EnsureInit();
        cuDeviceGet(out var device, deviceOrdinal).Ok();
        var arch = device.GetArchitecture();
        if (precision != VisionPrecision.Float32 && arch < 80)
        {
            throw new NotSupportedException("16-bit vision training requires CUDA compute capability 8.0 or later.");
        }
        var binary = Compile(_plan.Source(batchSize, numerics.DynamicLossScaling), arch);
        cuCtxCreate_v2(out _context, CUctx_flags.CU_CTX_SCHED_AUTO, device).Ok();
        try
        {
            var gradients = _plan.GradientLayout();
            var scratchSize = _plan.Steps.Max(s => s.ScratchSize(batchSize));
            long floats = (long)ParameterCount * 2 + OptimizerStateSize + 2L * _plan.StatCount +
                scratchSize + ControlSize + 2L * targetCount + 2L * batchSize + (numerics.DynamicLossScaling ? 3 : 0);
            floats += gradients.Item2.Sum(size => (long)batchSize * size);
            var features = _plan.UsesTensorCores ? (long)ParameterCount * sizeof(ushort) : 0;
            foreach (var step in _plan.Steps)
            {
                var count = checked(batchSize * step.Output.Elements);
                features += (long)count * FeatureBytes;
                floats += AuxiliarySize(step, count);
            }
            CheckDeviceMemory(floats * sizeof(float) + features);
            cuStreamCreate(out _stream, 0).Ok();
            cuModuleLoadData(out _module, binary).Ok();
            _parameters = Allocate(ParameterCount);
            _computeWeights = _plan.UsesTensorCores ? Allocate(ParameterCount, sizeof(ushort)) : default;
            _scratch = Allocate(scratchSize);
            _gradients = Allocate(ParameterCount);
            _optimizerState = Allocate(OptimizerStateSize);
            _stats = Allocate(checked(2 * _plan.StatCount));
            _control = Allocate(checked(ControlSize + 2 * targetCount));
            _targets = Offset(_control, ControlSize);
            _mask = Offset(_targets, targetCount);
            _metrics = Allocate(checked(2 * batchSize));
            if (numerics.DynamicLossScaling)
            {
                _lossScale = Allocate(3);
                Upload(_lossScale, [65536f, 0f, 0f]);
            }
            cuMemAllocHost(out _hostLabels, Bytes(checked(ControlSize + 2 * targetCount))).Ok();
            cuMemAllocHost(out _hostResult, Bytes(Math.Max(targetCount, 2 * batchSize))).Ok();
            Initialize(new Random(seed), gradients);
            cuCtxPopCurrent(out _).Ok();
        }
        catch
        {
            cuCtxDestroy(_context).Ok();
            throw;
        }
    }

    public int InputSize => _plan.Layers[0].Elements;
    public int OutputSize => _plan.Layers[^1].Elements;
    /// <summary>Maximum samples per update. A final partial batch uses its exact size.</summary>
    public int BatchSizeLimit => _capacity;
    public int ParameterCount => _plan.ParameterCount;
    /// <summary>The immutable update rule. Its state is private to this trainer.</summary>
    public Optimizer Optimizer => _plan.Optimizer;
    /// <summary>Storage format of every feature map, including those saved for backward.</summary>
    public VisionPrecision Precision => _plan.Precision;
    int FeatureBytes => Precision == VisionPrecision.Float32 ? sizeof(float) : sizeof(ushort);
    int OptimizerStateSize => checked(ParameterCount * Optimizer.StateBuffers);
    public int Updates { get; private set; }
    /// <summary>Seed for initialization, dropout and image training. Restored with the optimizer state.</summary>
    public int Seed { get; private set; }
    internal int GraphCount => _graphs.Count;
    internal int FusedBlocks => _plan.Steps.Count(s => s.Fused);

    static byte[] Compile(string source, int arch)
    {
        nvrtcCreateProgram(out var program, source, "vision.cu", 0, [], []).Ok();
        try
        {
            string[] options = [$"--gpu-architecture=sm_{arch}", "--std=c++17"];
            if (nvrtcCompileProgram(program, options.Length, options).IsError())
            {
                throw new InvalidOperationException(nvrtcGetProgramLogString(program));
            }
            return nvrtcGetCUBIN(program);
        }
        finally
        {
            nvrtcDestroyProgram(ref program).Ok();
        }
    }

    static void CheckDeviceMemory(long required)
    {
        cuMemGetInfo(out var free, out _).Ok();
        if ((ulong)required > free)
        {
            CUresult.CUDA_ERROR_OUT_OF_MEMORY.Ok();
        }
    }

    int AuxiliarySize(VisionPlan.Step step, int count) => step.Output.Op == Operation.MaxPool
        ? step.Fused ? (count - 1) / sizeof(float) + 1 : count
        : step.Layer.Op is Operation.LayerNorm or Operation.Attention ? step.TokenStateSize(_capacity) : 0;

    void Initialize(Random random, (int[] Slots, int[] Sizes) gradients)
    {
        var parameters = new float[ParameterCount];
        var stats = new float[2 * _plan.StatCount];
        var (slots, sizes) = gradients;
        var adjoints = Array.ConvertAll(sizes, size => Allocate(checked(_capacity * size)));
        for (var i = 0; i < _args.Length; ++i)
        {
            var step = _plan.Steps[i];
            var l = step.Layer;
            var count = checked(_capacity * step.Output.Elements);
            ref var a = ref _args[i];
            a.Y = Allocate(count, FeatureBytes);
            a.DY = adjoints[slots[i]];
            if (i == 0)
            {
                continue;
            }
            a.X = _args[step.Source].Y;
            a.DX = _args[step.Source].DY;
            if (step.Skip >= 0)
            {
                a.Skip = _args[step.Skip].Y;
                a.DSkip = _args[step.Skip].DY;
            }
            a.Control = _control;
            a.Salt = Array.IndexOf(_plan.Layers, l);
            a.Rate = l.Rate;
            a.P = Offset(_parameters, step.ParameterOffset);
            if (step.Tensor)
            {
                a.W = new(_computeWeights.Value + (nint)step.ParameterOffset * sizeof(ushort));
            }
            a.Scratch = _scratch;
            a.DP = Offset(_gradients, step.ParameterOffset);
            a.Aux = Allocate(AuxiliarySize(step, count));
            var weights = parameters.AsSpan(step.ParameterOffset, l.WeightCount);
            if (l.Op == Operation.BatchNorm)
            {
                weights.Fill(1f);
                a.Aux = Offset(_stats, 2 * step.StatOffset);
                stats.AsSpan(2 * step.StatOffset + l.Channels, l.Channels).Fill(1f);
            }
            else if (l.Op == Operation.LayerNorm)
            {
                weights.Fill(1f);
            }
            else if (l.WeightCount != 0)
            {
                var scale = l.Op == Operation.PositionEmbedding ? MathF.Sqrt(3f) * 0.02f : MathF.Sqrt(6f / l.FanIn);
                if (_numerics.FanOutInitialization && l.Op == Operation.Conv)
                {
                    var std = Math.Sqrt(2.0 / (l.Channels * l.KernelHeight * l.KernelWidth));
                    for (var j = 0; j < weights.Length; j += 2)
                    {
                        var radius = std * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble()));
                        var angle = 2 * Math.PI * random.NextDouble();
                        var (sin, cos) = Math.SinCos(angle);
                        weights[j] = (float)(radius * cos);
                        if (j + 1 < weights.Length)
                        {
                            weights[j + 1] = (float)(radius * sin);
                        }
                    }
                }
                else
                {
                    if (_numerics.FanOutInitialization && l.Op == Operation.Dense)
                    {
                        scale = 1f / MathF.Sqrt(l.FanIn);
                        weights = parameters.AsSpan(step.ParameterOffset, l.ParameterCount);
                    }
                    foreach (ref var weight in weights)
                    {
                        weight = (2 * random.NextSingle() - 1) * scale;
                    }
                }
            }
        }
        Upload(_parameters, parameters);
        Upload(_stats, stats);
        if (OptimizerStateSize != 0)
        {
            cuMemsetD8_v2(_optimizerState, 0, Bytes(OptimizerStateSize)).Ok();
        }
    }

    /// <summary>Runs forward, loss, reverse differentiation and one optimizer step.</summary>
    public VisionMetrics Train(VisionBatch batch, float learningRate, float weightDecay = 0)
    {
        if (!(learningRate > 0 && float.IsFinite(learningRate)) || weightDecay < 0 || !float.IsFinite(weightDecay))
        {
            throw new ArgumentException("Expected a positive finite rate and nonnegative finite weight decay.");
        }
        return Train(batch, new TrainingParameters(learningRate, weightDecay));
    }

    /// <summary>Runs one update with optional SGD momentum or AdamW beta1 override.</summary>
    /// <remarks>Reuses the same <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graph</see>.</remarks>
    public VisionMetrics Train(VisionBatch batch, TrainingParameters parameters) => Run(batch, Mode.Train, parameters);

    /// <summary>Scores a batch with dropout disabled and frozen normalization statistics.</summary>
    public VisionMetrics Evaluate(VisionBatch batch) => Run(batch, Mode.Evaluate, default);

    /// <summary>Predicts probabilities for classification or raw values for regression.</summary>
    public void Predict(ReadOnlySpan<float> images, Span<float> output)
    {
        var n = BatchSize(images);
        if (output.Length != n * OutputSize)
        {
            throw new ArgumentException("Expected one output vector per image.", nameof(output));
        }
        WriteInput(images);
        Replay(Mode.Predict, n);
        CopyPredictions(n, output);
    }

    void CopyPredictions(int n, Span<float> output, bool probabilities = true)
    {
        if (Precision == VisionPrecision.Float32)
        {
            Host(_hostResult, output.Length).CopyTo(output);
        }
        else
        {
            var bits = MemoryMarshal.Cast<float, ushort>(Host(_hostResult, (output.Length + 1) / 2));
            for (var i = 0; i < output.Length; ++i)
            {
                output[i] = Precision == VisionPrecision.Float16
                    ? (float)BitConverter.UInt16BitsToHalf(bits[i])
                    : BitConverter.Int32BitsToSingle(bits[i] << 16);
            }
        }
        if (probabilities && _plan.Loss == VisionLoss.CrossEntropy)
        {
            for (var i = 0; i < n; ++i)
            {
                var row = output.Slice(i * OutputSize, OutputSize);
                var max = row[0];
                foreach (var x in row)
                {
                    max = Math.Max(max, x);
                }
                float total = 0;
                foreach (ref var x in row)
                {
                    x = MathF.Exp(x - max);
                    total += x;
                }
                foreach (ref var x in row)
                {
                    x /= total;
                }
            }
        }
    }

    int BatchSize(ReadOnlySpan<float> images)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (images.IsEmpty || images.Length % InputSize != 0 || images.Length / InputSize > _capacity)
        {
            throw new ArgumentException($"Expected 1 to {_capacity} images of {InputSize} values.", nameof(images));
        }
        return images.Length / InputSize;
    }

    VisionMetrics Run(VisionBatch batch, Mode mode, TrainingParameters parameters)
    {
        var n = BatchSize(batch.Images.Span);
        var labels = Host(_hostLabels, ControlSize + 2 * _capacity * OutputSize);
        double? product = null;
        var control = mode == Mode.Train ? Schedule(parameters, out product) : default;
        MemoryMarshal.Write(MemoryMarshal.AsBytes(labels), in control);
        var targets = labels.Slice(ControlSize, _capacity * OutputSize);
        var masks = labels[(ControlSize + targets.Length)..];
        if (batch.Targets.Length != n * OutputSize || (!batch.Mask.IsEmpty && batch.Mask.Length != batch.Targets.Length))
        {
            throw new ArgumentException("Expected one target and optional mask vector per image.", nameof(batch));
        }
        var used = 0;
        var classify = _plan.Loss == VisionLoss.CrossEntropy;
        for (var i = 0; i < n; ++i)
        {
            var row = batch.Targets.Span.Slice(i * OutputSize, OutputSize);
            var mask = batch.Mask.IsEmpty ? default : batch.Mask.Span.Slice(i * OutputSize, OutputSize);
            var dest = used * OutputSize;
            double total = 0;
            for (var j = 0; j < OutputSize; ++j)
            {
                var weight = mask.IsEmpty ? 1f : mask[j];
                if (!float.IsFinite(weight) || weight < 0 ||
                    (weight > 0 && (!float.IsFinite(row[j]) || (classify && row[j] < 0))))
                {
                    throw new ArgumentException("Invalid target or mask value.", nameof(batch));
                }
                masks[dest + j] = weight;
                targets[dest + j] = weight == 0 ? 0 : classify ? row[j] * weight : row[j];
                total += classify ? targets[dest + j] : weight;
            }
            if (total == 0 && !mask.IsEmpty)
            {
                continue;
            }
            if (total == 0 || total > float.MaxValue)
            {
                throw new ArgumentException("Expected a finite, positive target weight.", nameof(batch));
            }
            if (classify && total != 1)
            {
                foreach (ref var value in targets.Slice(dest, OutputSize))
                {
                    value /= (float)total;
                }
            }
            if (!mask.IsEmpty)
            {
                WriteInput(batch.Images.Span.Slice(i * InputSize, InputSize), used * InputSize);
            }
            used++;
        }
        if (used == 0)
        {
            return default;
        }
        if (batch.Mask.IsEmpty)
        {
            WriteInput(batch.Images.Span);
        }
        Replay(mode, used);
        var metrics = Host(_hostResult, 2 * used);
        double loss = 0, error = 0;
        for (var i = 0; i < used; ++i)
        {
            loss += metrics[2 * i];
            error += metrics[2 * i + 1];
        }
        if (!double.IsFinite(loss) || !double.IsFinite(error))
        {
            throw new ArithmeticException("Non-finite network result. Restore a checkpoint before continuing.");
        }
        if (mode == Mode.Train)
        {
            _beta1Product = product;
            Updates++;
        }
        return new(used, loss / used, error / used);
    }

    /// <summary>Trains from fresh epoch streams, selecting and restoring the lowest validation loss.</summary>
    /// <remarks>Epochs are one-based. The schedule receives epoch and completed optimizer steps.</remarks>
    public VisionEpoch Fit(int epochs, Func<int, IEnumerable<VisionBatch>> train,
        Func<IEnumerable<VisionBatch>> validate, Func<int, int, float> learningRate,
        float weightDecay = 0, Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        ArgumentNullException.ThrowIfNull(train);
        ArgumentNullException.ThrowIfNull(validate);
        ArgumentNullException.ThrowIfNull(learningRate);
        return FitCore(epochs, epoch => Measure(train(epoch), epoch), () => Measure(validate(), 0),
            progress, cancellationToken);

        VisionMetrics Measure(IEnumerable<VisionBatch> batches, int epoch)
        {
            var samples = 0;
            double loss = 0, error = 0;
            foreach (var batch in batches)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var m = epoch == 0 ? Evaluate(batch) : Train(batch, learningRate(epoch, Updates), weightDecay);
                samples = checked(samples + m.Samples);
                loss += m.Samples * m.Loss;
                error += m.Samples * m.Error;
            }
            if (samples == 0)
            {
                throw new InvalidOperationException("An epoch must contain labeled images.");
            }
            return new(samples, loss / samples, error / samples);
        }
    }

    internal VisionEpoch FitCore(int epochs, Func<int, VisionMetrics> train, Func<VisionMetrics>? validate,
        Action<VisionEpoch>? progress, CancellationToken cancellationToken, int? patience = null)
    {
        float[]? checkpoint = null;
        int bestUpdates = 0, bestSeed = 0;
        double? bestProduct = null;
        VisionEpoch selected = default;
        for (var i = 0; i < epochs; ++i)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var training = train(i + 1);
            cancellationToken.ThrowIfCancellationRequested();
            var result = new VisionEpoch(i + 1, training, validate?.Invoke() ?? default);
            if (validate == null)
            {
                selected = result;
            }
            else if (i == 0 || result.Validation.Loss < selected.Validation.Loss)
            {
                selected = result;
                checkpoint ??= new float[StateSize];
                DownloadState(checkpoint);
                bestUpdates = Updates;
                bestSeed = Seed;
                bestProduct = _beta1Product;
            }
            progress?.Invoke(result);
            if (result.Epoch - selected.Epoch >= patience)
            {
                break;
            }
        }
        if (checkpoint != null)
        {
            RestoreState(checkpoint, bestUpdates, bestSeed, bestProduct);
        }
        return selected;
    }

    Control Schedule(TrainingParameters parameters, out double? product)
    {
        var (rate, decay, momentum) = parameters;
        LearningRates.CheckRate(rate, nameof(parameters.LearningRate));
        TrainingParameters.CheckDecay(decay);
        if (momentum is double value && !(value >= 0 && value < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(parameters.Momentum));
        }
        var step = checked(Updates + 1);
        var seed = unchecked(Seed + step);
        product = null;
        if (Optimizer is AdamW adam)
        {
            var beta1 = momentum ?? adam.Beta1;
            if (_beta1Product.HasValue || beta1 != adam.Beta1)
            {
                product = (_beta1Product ?? Math.Pow(adam.Beta1, Updates)) * beta1;
            }
            var first = (float)(1 / (1 - (product ?? Math.Pow(adam.Beta1, step))));
            var second = (float)(1 / (1 - Math.Pow(adam.Beta2, step)));
            return new(rate, decay, first, second, (float)(1 - beta1), seed);
        }
        var sgd = (Sgd)Optimizer;
        var coefficient = (float)(momentum ?? sgd.Momentum);
        if (coefficient >= 1 || (sgd.Nesterov && coefficient == 0))
        {
            throw new ArgumentOutOfRangeException(nameof(parameters.Momentum));
        }
        if (sgd.Momentum == 0 && coefficient != 0)
        {
            throw new InvalidOperationException("Compile SGD with nonzero momentum to schedule velocity updates.");
        }
        return new(rate, decay, 1, 1, coefficient, seed);
    }

    Span<float> FloatInput(int length)
    {
        if (_hostImages == IntPtr.Zero)
        {
            cuCtxPushCurrent(_context).Ok();
            try
            {
                cuMemAllocHost(out _hostImages, Bytes(_capacity * InputSize)).Ok();
            }
            finally
            {
                cuCtxPopCurrent(out _).Ok();
            }
        }
        return Host(_hostImages, length);
    }

    static readonly int ControlSize = Unsafe.SizeOf<Control>() / sizeof(float);
    static nuint Bytes(int count) => (nuint)count * sizeof(float);
    static CUdeviceptr Offset(CUdeviceptr ptr, int start) => new(ptr.Value + (nint)Bytes(start));
    static unsafe Span<float> Host(IntPtr ptr, int count) => new((void*)ptr, count);

    void WriteInput(ReadOnlySpan<float> values, int offset = 0)
    {
        var staging = FloatInput(offset + values.Length);
        if (Precision == VisionPrecision.Float32)
        {
            values.CopyTo(staging[offset..]);
            return;
        }
        var bits = MemoryMarshal.Cast<float, ushort>(staging)[offset..];
        for (var i = 0; i < values.Length; ++i)
        {
            var value = values[i];
            if (Precision == VisionPrecision.Float16)
            {
                bits[i] = BitConverter.HalfToUInt16Bits((Half)value);
            }
            else
            {
                var word = (uint)BitConverter.SingleToInt32Bits(value);
                bits[i] = float.IsNaN(value) ? (ushort)0x7fff : (ushort)((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
            }
        }
    }

    static CUdeviceptr Allocate(int count, int elementBytes = sizeof(float))
    {
        if (count == 0)
        {
            return default;
        }
        cuMemAlloc_v2(out var ptr, (nuint)count * (nuint)elementBytes).Ok();
        return ptr;
    }

    static unsafe void Upload(CUdeviceptr ptr, ReadOnlySpan<float> data)
    {
        if (!data.IsEmpty)
        {
            fixed (float* p = data)
            {
                cuMemcpyHtoD_v2(ptr, (IntPtr)p, Bytes(data.Length)).Ok();
            }
        }
    }

    /// <summary>Releases captured graphs, page-locked buffers and the private CUDA context.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        cuCtxPushCurrent(_context).Ok();
        try
        {
            foreach (var graph in _graphs.Values)
            {
                cuGraphExecDestroy(graph).Ok();
            }
            if (_hostImages != IntPtr.Zero)
            {
                cuMemFreeHost(_hostImages).Ok();
            }
            cuMemFreeHost(_hostLabels).Ok();
            cuMemFreeHost(_hostResult).Ok();
            foreach (var slot in _slots)
            {
                cuMemFreeHost(slot.Host).Ok();
                cuMemFreeHost(slot.Result).Ok();
            }
        }
        finally
        {
            cuCtxDestroy(_context).Ok();
        }
    }
}
