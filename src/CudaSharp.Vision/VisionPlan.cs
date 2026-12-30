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
    internal sealed record Step(VisionLayer Layer, VisionLayer Output, int Source, int Skip,
        int ParameterOffset, int StatOffset)
    {
        public bool Fused => Layer != Output;
        public bool NeedsBackward => Source != 0 || Skip >= 0 || Layer.Op == Operation.BatchNorm;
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
    }

    public VisionPlan(VisionLayer output, bool fuse, VisionLoss loss)
        : this(output, fuse, loss, AdamW.Default)
    {
    }

    public VisionPlan(VisionLayer output, bool fuse, VisionLoss loss, Optimizer optimizer)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        Optimizer = optimizer;
        Loss = loss;
        Layers = output.TopologicalOrder();
        FuseClassifier = fuse && output.Op == Operation.Dense && output.Elements <= 32 && loss == VisionLoss.CrossEntropy;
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
                if (source + 1 < Layers.Length && Layers[source + 1] is { Op: Operation.MaxPool, KernelWidth: 2 } pool &&
                    pool.Source == Layers[source])
                {
                    i = source + 1;
                }
            }
            var last = Layers[i];
            indices.Add(last, steps.Count);
            steps.Add(new(layer, last, layer.Source == null ? -1 : indices[layer.Source],
                layer.Skip == null ? -1 : indices[layer.Skip], ParameterCount, StatCount));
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
    public Optimizer Optimizer { get; }
    public int ParameterCount { get; }
    public int StatCount { get; }
    public bool FuseClassifier { get; }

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

    public string Source()
    {
        var code = new StringBuilder(VisionKernels.Source);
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
                Operation.Conv => $"Conv<{x.Channels},{x.Height},{x.Width},{y.Channels},{y.Height},{y.Width}," +
                    $"{l.KernelWidth},{l.Stride},{l.Padding},{l.Groups},{bias},{(step.Fused ? 2 : 1)}," +
                    $"{(step.Fused && y.Source == l ? 0 : 1)},{add},{step.InputTile},{step.OutputTile}>",
                Operation.Dense => $"Dense<{x.Elements},{y.Elements},{bias},{add}>",
                Operation.BatchNorm => $"Norm<{x.Channels},{x.Height * x.Width},{add}," +
                    $"{(step.Fused ? y.Op.ToString() : "Identity")}>",
                Operation.Concat => $"Concat<{x.Elements},{l.Skip!.Elements},{add},{addSkip}>",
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
            }
            if (l.Op is Operation.Dense or Operation.Conv)
            {
                Kernel($"w{i}", $"L{i}::weights(a)");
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
        return code.ToString();

        void Kernel(string name, string body) =>
            code.AppendLine($"extern \"C\" __global__ void {name}(Args a) {{ {body}; }}");
    }
}
