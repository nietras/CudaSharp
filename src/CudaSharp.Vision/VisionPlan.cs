using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using static CudaSharp.Vision.VisionLayer;

namespace CudaSharp.Vision;

// Keep the logical graph intact for serialization. Only the execution plan folds single-consumer edges.
sealed class VisionPlan
{
    const int NormTileSize = 4096;

    internal sealed record Step(VisionLayer Layer, VisionLayer Output, int Source, int Skip,
        int ParameterOffset, int StatOffset, bool Tensor, bool Blocked)
    {
        public bool Fused => Layer != Output;
        public bool NeedsBackward => Source != 0 || Skip >= 0 || Layer.Op == Operation.BatchNorm;
        public bool HasWeightKernel => Layer.Op is Operation.Conv or Operation.Dense or
            Operation.LayerNorm or Operation.PositionEmbedding;
        public int InputTile => Layer.Op == Operation.Conv && Layer.Source!.Channels / Layer.Groups % 4 == 0 ? 4 : 1;

        public int OutputTile
        {
            get
            {
                // Tiny pointwise layers need more independent threads than a filter tile leaves.
                if (Layer.Op != Operation.Conv || (Layer.KernelWidth == 1 && Output.Height * Output.Width < 16))
                {
                    return 1;
                }
                var channels = Layer.Channels / Layer.Groups;
                return (channels % 4) switch { 0 => 4, 2 => 2, _ => 1 };
            }
        }

        public int WeightBlocks => Layer.WeightCount / InputTile + (Layer.ParameterCount - Layer.WeightCount);
        public int Area => Output.Height * Output.Width;
        int TensorInputChannels => Layer.Op == Operation.Dense ? Layer.FanIn : Layer.Source!.Channels;
        int TensorInputArea => Layer.Op == Operation.Dense ? 1 : Layer.Source!.Height * Layer.Source.Width;
        public int TensorForwardBlocks(int n) => Blocked
            ? Tiles(Output.Channels, 32) * Tiles(n * Area, 64)
            : Tiles(Tiles(Output.Channels, 16) * Tiles(n * Area, 8), 8);
        public int TensorBackwardBlocks(int n)
        {
            var samples = n * TensorInputArea;
            if (!Blocked)
            {
                return Tiles(Tiles(TensorInputChannels, 16) * Tiles(samples, 8), 8);
            }
            var phased = Layer is { KernelWidth: 3, Stride: 2, Padding: 1 } &&
                Layer.Source!.Height % 2 == 0 && Layer.Source.Width % 2 == 0;
            var columns = phased ? 4 * Tiles(samples / 4, 64) : Tiles(samples, 64);
            return Tiles(TensorInputChannels, 32) * columns;
        }

        int BlockedWeightTiles => Tiles(Output.Channels, 32) * Tiles(Layer.FanIn, 64);
        // Keep small filters parallel without reserving 32 partial gradients for wide filters.
        public int TensorWeightSplitLimit => Blocked && Layer.KernelWidth > 1
            ? Math.Clamp(Tiles(1024, BlockedWeightTiles), 8, 128)
            : 32;

        public int TensorWeightBlocks(int n)
        {
            var samples = n * Area;
            var chunk = Math.Max(256, Tiles(samples, TensorWeightSplitLimit * 16) * 16);
            var splits = Tiles(samples, chunk);
            return Blocked ? splits * BlockedWeightTiles
                : Tiles(splits * Tiles(Output.Channels, 16) * Tiles(Layer.FanIn, 8), 8);
        }

        public bool PackAdjoints => Blocked && Layer.KernelWidth == 3;
        public int TensorWeightScratch(int n) =>
            checked(Math.Min(TensorWeightSplitLimit, Tiles(n * Area, 256)) * Layer.WeightCount);
        public int TensorScratch(int n) =>
            checked(TensorWeightScratch(n) + (PackAdjoints ? Tiles(n * Output.Elements, 2) : 0));

        public int NormTiles(int n) => n * Area < 4 * NormTileSize ? 1 : Tiles(n * Area, NormTileSize);

        public int TokenNormBlocks(int n) => Tiles(n * Area, 64);
        public int AttentionBlocks(int n) => checked(n * Layer.Groups * Tiles(Area, 16));

        public int TokenStateSize(int n) => Layer.Op switch
        {
            Operation.LayerNorm => checked(2 * n * Area),
            Operation.Attention => checked(2 * n * Layer.Groups * Area),
            _ => 0
        };

        public int ScratchSize(int n) => Tensor ? TensorScratch(n) :
            Layer.Op == Operation.BatchNorm && NormTiles(n) > 1 ? checked(2 * Layer.Channels * NormTiles(n)) : 0;

        static int Tiles(int count, int width) => 1 + (count - 1) / width;
    }

    public VisionPlan(VisionLayer output, bool fuse, VisionLoss loss)
        : this(output, fuse, loss, AdamW.Default)
    {
    }

    public VisionPlan(VisionLayer output, bool fuse, VisionLoss loss, Optimizer optimizer,
        VisionPrecision precision = VisionPrecision.Float32, bool fuseClassifier = true)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        if (!Enum.IsDefined(precision))
        {
            throw new ArgumentOutOfRangeException(nameof(precision));
        }
        Precision = precision;
        Optimizer = optimizer;
        Loss = loss;
        Layers = output.TopologicalOrder();
        FuseClassifier = fuseClassifier && precision == VisionPrecision.Float32 && fuse && output.Op == Operation.Dense &&
            output.Elements <= 32 && loss == VisionLoss.CrossEntropy;
        var uses = Layers.ToDictionary(l => l, _ => 0);
        foreach (var layer in Layers)
        {
            if (layer.Source != null)
            {
                uses[layer.Source]++;
            }
            if (layer.Skip != null)
            {
                uses[layer.Skip]++;
            }
        }

        var indices = new Dictionary<VisionLayer, int>();
        var steps = new List<Step>();
        for (var i = 0; i < Layers.Length; ++i)
        {
            var layer = Layers[i];
            var canFuse = fuse && uses[layer] == 1 && i + 1 < Layers.Length && Layers[i + 1].Source == layer;
            if (canFuse && layer.Op == Operation.BatchNorm &&
                Layers[i + 1].Op is Operation.ReLU or Operation.Swish or Operation.Sigmoid)
            {
                ++i;
            }
            else if (canFuse && layer is { Op: Operation.Conv, Stride: 1 })
            {
                var source = i;
                if (Layers[i + 1].Op == Operation.ReLU && uses[Layers[i + 1]] == 1)
                {
                    source++;
                }
                if (source + 1 < Layers.Length &&
                    Layers[source + 1] is { Op: Operation.MaxPool, KernelWidth: 2, Stride: 2, Padding: 0 } pool &&
                    pool.Source == Layers[source])
                {
                    i = source + 1;
                }
            }
            var last = Layers[i];
            var tensor = precision != VisionPrecision.Float32 && layer == last && layer.Channels >= 16 &&
                layer.FanIn >= 16 && (layer.Op == Operation.Dense || layer is { Op: Operation.Conv, Groups: 1 });
            var area = layer.Height * layer.Width;
            var blocked = tensor && fuse && layer.Op == Operation.Conv && layer.Channels % 32 == 0 &&
                (layer.KernelWidth switch
                {
                    1 => layer is { Stride: 1, Padding: 0, FanIn: >= 128, Channels: >= 128 } &&
                        layer.FanIn % 64 == 0 && area >= 32,
                    3 => layer is { Stride: 1 or 2, Padding: 1, Channels: >= 64 } &&
                        layer.FanIn % 64 == 0 && area >= 25,
                    // The RGB stem has a partial weight tile but does not compute input adjoints.
                    7 => layer is
                    {
                        Stride: 2, Padding: 3, Channels: >= 64,
                        Source: { Op: Operation.Input, Channels: 3 }
                    } && area >= 32,
                    _ => false
                });
            indices.Add(last, steps.Count);
            steps.Add(new(layer, last, layer.Source == null ? -1 : indices[layer.Source],
                layer.Skip == null ? -1 : indices[layer.Skip], ParameterCount, StatCount, tensor, blocked));
            ParameterCount = checked(ParameterCount + layer.ParameterCount);
            if (layer.Op == Operation.BatchNorm)
            {
                StatCount = checked(StatCount + 2 * layer.Channels);
            }
        }
        Steps = steps.ToArray();
        if (ParameterCount == 0 || output.Width != 1 || output.Height != 1)
        {
            throw new ArgumentException("Expected a trainable network ending in one vector per image.", nameof(output));
        }
    }

    public VisionLayer[] Layers { get; }
    public Step[] Steps { get; }
    public VisionLoss Loss { get; }
    public VisionPrecision Precision { get; }
    public Optimizer Optimizer { get; }
    public int ParameterCount { get; }
    public int StatCount { get; }
    public bool HasCustomBatchNorm => Layers.Any(l => l.Epsilon != DefaultBatchNormEpsilon);
    public bool FuseClassifier { get; }
    public bool UsesTensorCores => Steps.Any(s => s.Tensor);

    // A chain needs only two adjoint buffers. A skip edge keeps its destination live
    // until all branches have contributed and the producer has run backward.
    public (int[] Slots, int[] Sizes) GradientLayout()
    {
        var slots = new int[Steps.Length];
        Array.Fill(slots, -1);
        var free = new Stack<int>();
        var sizes = new List<int>();
        Rent(Steps.Length - 1);
        for (var i = Steps.Length - 1; i > 0; --i)
        {
            Rent(Steps[i].Source);
            Rent(Steps[i].Skip);
            free.Push(slots[i]);
        }
        return (slots, sizes.ToArray());

        void Rent(int i)
        {
            if (i < 0 || slots[i] >= 0)
            {
                return;
            }
            if (!free.TryPop(out var slot))
            {
                slot = sizes.Count;
                sizes.Add(0);
            }
            slots[i] = slot;
            sizes[slot] = Math.Max(sizes[slot], Steps[i].Output.Elements);
        }
    }

    public string Source(int capacity, bool scaleGradients = false)
    {
        var code = new StringBuilder();
        code.AppendLine(CultureInfo.InvariantCulture, $"#define VISION_PRECISION {(int)Precision}");
        code.AppendLine(VisionKernels.Source);
        if (Layers.Any(l => l.Op is Operation.LayerNorm or Operation.PositionEmbedding or Operation.Attention))
        {
            code.AppendLine(VisionTransformerKernels.Source);
        }
        if (UsesTensorCores)
        {
            Kernel("cast_weights", "castWeights(a)");
        }
        if (Steps.Any(s => s.PackAdjoints))
        {
            Kernel("pack_adjoints", "packAdjoints(a)");
        }
        var input = Layers[0];
        Kernel("decode", $"decodeImpl<{input.Channels},{input.Height},{input.Width}>(a)");
        // Reverse execution order: the first writer overwrites, subsequent residual paths accumulate.
        var written = new HashSet<int>();
        for (var i = Steps.Length - 1; i > 0; --i)
        {
            var step = Steps[i];
            var l = step.Layer;
            var x = Steps[step.Source].Output;
            var y = step.Output;
            var bias = l.ParameterCount > l.WeightCount ? 1 : 0;
            var addSkip = step.Skip >= 0 && !written.Add(step.Skip) ? 1 : 0;
            var add = written.Add(step.Source) ? 0 : 1;
            var op = l.Op switch
            {
                Operation.Dense when step.Tensor => $"TensorAffine<{l.FanIn},1,1,{y.Channels},1,1,1,1,0,{bias},{add}>",
                Operation.Conv when step.Blocked =>
                    $"BlockedAffine<{x.Channels},{x.Height},{x.Width},{y.Channels},{y.Height},{y.Width}," +
                    $"{l.KernelWidth},{l.Stride},{l.Padding},{bias},{add},{step.TensorWeightSplitLimit}>",
                Operation.Conv when step.Tensor => $"TensorAffine<{x.Channels},{x.Height},{x.Width}," +
                    $"{y.Channels},{y.Height},{y.Width},{l.KernelWidth},{l.Stride},{l.Padding},{bias},{add}>",
                Operation.Conv => $"Conv<{x.Channels},{x.Height},{x.Width},{y.Channels},{y.Height},{y.Width}," +
                    $"{l.KernelWidth},{l.Stride},{l.Padding},{l.Groups},{bias},{(step.Fused ? 2 : 1)}," +
                    $"{(step.Fused && y.Source == l ? 0 : 1)},{add},{step.InputTile},{step.OutputTile}>",
                Operation.Dense => $"Dense<{x.Elements},{y.Elements},{bias},{add}>",
                Operation.BatchNorm => $"Norm<{x.Channels},{step.Area},{NormTileSize}," +
                    $"{BitConverter.SingleToUInt32Bits(l.Epsilon)}u,{add}," +
                    $"{(step.Fused ? y.Op.ToString() : "Identity")}>",
                Operation.LayerNorm => $"TokenNorm<{l.Channels},{step.Area},{BitConverter.SingleToUInt32Bits(LayerNormEpsilon)}u,{add}>",
                Operation.PositionEmbedding => $"Position<{l.Elements},{add}>",
                Operation.Attention => $"Attention<{l.Groups},{l.Channels / l.Groups},{step.Area},{add}>",
                Operation.Blur => $"Blur<{l.Height},{l.Width},{add}>",
                Operation.Concat => $"Concat<{x.Elements},{l.Skip!.Elements},{add},{addSkip}>",
                Operation.MaxPool when l.Padding != 0 || l.Stride != l.KernelWidth =>
                    $"OverlappingMax<{x.Height},{x.Width},{l.KernelWidth},{l.Stride},{l.Padding},{add}>",
                Operation.MaxPool or Operation.AveragePool =>
                    $"Pool<{x.Height},{x.Width},{l.KernelHeight},{l.KernelWidth},{(l.Op == Operation.MaxPool ? 1 : 0)},{add}>",
                _ => $"Point<{l.Op},{add},{addSkip}>"
            };
            code.AppendLine(CultureInfo.InvariantCulture, $"using L{i} = {op};");
            Kernel($"f{i}", $"L{i}::forward(a)");
            if (FuseClassifier && i == Steps.Length - 1)
            {
                Kernel("classifier", $"L{i}::classifier(a)");
            }
            if (step.NeedsBackward)
            {
                Kernel($"b{i}", $"L{i}::backward(a)");
                if (l.Op == Operation.Attention)
                {
                    Kernel($"kv{i}", $"L{i}::backwardKV(a)");
                }
            }
            if (l.Op == Operation.BatchNorm && step.NormTiles(capacity) > 1)
            {
                Kernel($"nf_part{i}", $"L{i}::forwardPartial(a)");
                Kernel($"nf_stats{i}", $"L{i}::forwardStats(a)");
                Kernel($"nf_apply{i}", $"L{i}::forwardApply(a)");
                Kernel($"nb_part{i}", $"L{i}::backwardPartial(a)");
                Kernel($"nb_stats{i}", $"L{i}::backwardStats(a)");
                Kernel($"nb_apply{i}", $"L{i}::backwardApply(a)");
            }
            if (step.HasWeightKernel)
            {
                Kernel($"w{i}", $"L{i}::weights(a)");
                if (step.Tensor)
                {
                    Kernel($"dw{i}", $"L{i}::finishWeights(a)");
                }
            }
        }
        var outputs = Layers[^1].Channels;
        Kernel("objective", $"objectiveImpl<{outputs},{Loss}>(a)");
        Kernel("update", Optimizer switch
        {
            AdamW adam => FormattableString.Invariant(
                $"adamW(a, {1 - adam.Beta2:E9}f, {adam.Epsilon:E9}f)"),
            Sgd sgd => $"sgd<{sgd.StateBuffers},{(sgd.Nesterov ? 1 : 0)}>(a)",
            _ => throw new NotSupportedException(Optimizer.GetType().Name)
        });
        if (scaleGradients)
        {
            Kernel("scale_check", "checkScale(a)");
            Kernel("scale_update", "updateScale(a)");
        }
        return code.ToString();

        void Kernel(string name, string body) =>
            code.AppendLine($"extern \"C\" __global__ void {name}(Args a) {{ {body}; }}");
    }
}
