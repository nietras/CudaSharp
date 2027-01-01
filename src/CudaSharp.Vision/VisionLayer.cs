using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace CudaSharp.Vision;

/// <summary>Immutable layer in a single-input, planar FP32 image graph. Width varies fastest.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html"/>.</remarks>
public sealed class VisionLayer
{
    internal const float DefaultBatchNormEpsilon = 1e-5f;
    internal const float LayerNormEpsilon = 1e-6f;
    internal const int MaxAttentionTokens = 384;

    internal enum Operation
    {
        Input, Conv, Dense, BatchNorm, ReLU, Sigmoid, Swish, Dropout, MaxPool, AveragePool, Add, Concat,
        LayerNorm, PositionEmbedding, Attention, Gelu, Blur
    }

    VisionLayer(Operation op, VisionLayer? input, int channels, int height, int width,
        int kernelHeight = 1, int kernelWidth = 1, int stride = 1, int padding = 0, int groups = 1,
        bool bias = false, float rate = 0, VisionLayer? skip = null, float epsilon = DefaultBatchNormEpsilon)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        Op = op;
        Source = input;
        Skip = skip;
        Channels = channels;
        Height = height;
        Width = width;
        Elements = checked(channels * height * width);
        KernelHeight = kernelHeight;
        KernelWidth = kernelWidth;
        Stride = stride;
        Padding = padding;
        Groups = groups;
        Rate = rate;
        Epsilon = epsilon;
        FanIn = op switch
        {
            Operation.Conv => checked(input!.Channels / groups * kernelHeight * kernelWidth),
            Operation.Dense => input!.Elements,
            Operation.BatchNorm or Operation.LayerNorm => 1,
            _ => 0
        };
        WeightCount = op == Operation.PositionEmbedding ? Elements : checked(channels * FanIn);
        ParameterCount = checked(WeightCount + (bias ? channels : 0));
    }

    public int Channels { get; }
    public int Height { get; }
    public int Width { get; }
    public int Elements { get; }
    public int ParameterCount { get; }
    internal Operation Op { get; }
    internal VisionLayer? Source { get; }
    internal VisionLayer? Skip { get; }
    internal int KernelHeight { get; }
    internal int KernelWidth { get; }
    internal int Stride { get; }
    internal int Padding { get; }
    internal int Groups { get; }
    internal float Rate { get; }
    internal float Epsilon { get; }
    internal int FanIn { get; }
    internal int WeightCount { get; }

    /// <summary>Defines one image per sample in channel, row, column order.</summary>
    public static VisionLayer Input(int channels, int height, int width) =>
        new(Operation.Input, null, channels, height, width);

    /// <summary>Applies a reusable module to this graph, including a custom C# function or method group.</summary>
    public VisionLayer Apply(VisionModule module)
    {
        ArgumentNullException.ThrowIfNull(module);
        var output = module(this);
        if (output == null || output.Root() != Root())
        {
            throw new ArgumentException("A module must return a layer on the supplied input graph.", nameof(module));
        }
        return output;
    }

    /// <summary>Lists the logical layers, input edges, CHW output shapes and trainable parameter counts
    /// without compiling kernels. Shared layers are counted once.</summary>
    public string Summary()
    {
        var layers = TopologicalOrder();
        var indices = new Dictionary<VisionLayer, int>();
        var text = new StringBuilder();
        text.AppendLine("Layer  Operation          Inputs    Output (C x H x W)    Parameters");
        long total = 0;
        for (var i = 0; i < layers.Length; ++i)
        {
            var layer = layers[i];
            var inputs = layer.Source == null ? "-" : indices[layer.Source].ToString(CultureInfo.InvariantCulture);
            if (layer.Skip != null)
            {
                inputs += "," + indices[layer.Skip].ToString(CultureInfo.InvariantCulture);
            }
            var shape = $"{layer.Channels} x {layer.Height} x {layer.Width}";
            text.AppendLine(CultureInfo.InvariantCulture,
                $"{i,-7}{layer.Op,-19}{inputs,-10}{shape,-22}{layer.ParameterCount,10}");
            total += layer.ParameterCount;
            indices.Add(layer, i);
        }
        return text.Append(CultureInfo.InvariantCulture, $"Total parameters: {total}").ToString();
    }

    /// <summary>Applies square cross-correlation with symmetric zero padding and optional channel groups.</summary>
    public VisionLayer Conv2D(int channels, int kernelSize = 3, int stride = 1, int padding = 0,
        int groups = 1, bool bias = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        ArgumentOutOfRangeException.ThrowIfNegative(padding);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(padding, kernelSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(groups);
        if (Channels % groups != 0 || channels % groups != 0)
        {
            throw new ArgumentException("Groups must divide both input and output channels.", nameof(groups));
        }
        return new(Operation.Conv, this, channels, Extent(Height), Extent(Width),
            kernelSize, kernelSize, stride, padding, groups, bias);

        int Extent(int size)
        {
            var available = checked(size + 2 * padding - kernelSize);
            ArgumentOutOfRangeException.ThrowIfNegative(available, nameof(kernelSize));
            return available / stride + 1;
        }
    }

    /// <summary>Flattens each sample and applies a learned affine projection.</summary>
    public VisionLayer Dense(int outputs, bool bias = true) => new(Operation.Dense, this, outputs, 1, 1, bias: bias);

    /// <summary>Normalizes the channels independently at each spatial position with learned scale and bias.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Normalizations.html"/>.</remarks>
    public VisionLayer LayerNorm() => new(Operation.LayerNorm, this, Channels, Height, Width, bias: true);

    /// <summary>Adds a learned embedding for each channel and spatial position, shared across images.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/tensorrt/latest/"/>.</remarks>
    public VisionLayer PositionEmbedding() => new(Operation.PositionEmbedding, this, Channels, Height, Width);

    /// <summary>Applies multi-head self-attention to packed query, key and value channel groups.</summary>
    /// <remarks>The input has three equal channel groups ordered Q, K, V; each holds all heads.
    /// The spatial grid supplies up to 384 tokens. See
    /// <see href="https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Attention.html"/>.</remarks>
    public VisionLayer ScaledDotProductAttention(int heads)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(heads);
        if (Channels % 3 != 0 || Channels / 3 % heads != 0)
        {
            throw new ArgumentException("Each query, key and value projection must contain the same number of heads.",
                nameof(heads));
        }
        ArgumentOutOfRangeException.ThrowIfGreaterThan(Height * Width, MaxAttentionTokens);
        return new(Operation.Attention, this, Channels / 3, Height, Width, groups: heads);
    }

    /// <summary>Applies the Gaussian error linear unit.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/tensorrt/latest/"/>.</remarks>
    public VisionLayer Gelu() => new(Operation.Gelu, this, Channels, Height, Width);

    /// <summary>Normalizes each channel over the batch and spatial axes; inference uses moving statistics.</summary>
    public VisionLayer BatchNorm(float updateRate = 0.1f) => BatchNorm(updateRate, DefaultBatchNormEpsilon);

    /// <summary>Normalizes each channel using a positive epsilon added to the variance.</summary>
    public VisionLayer BatchNorm(float updateRate, float epsilon)
    {
        if (!(updateRate > 0 && updateRate <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(updateRate));
        }
        if (!(epsilon > 0) || !float.IsFinite(epsilon))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon));
        }
        return new(Operation.BatchNorm, this, Channels, Height, Width, bias: true, rate: updateRate, epsilon: epsilon);
    }

    /// <summary>Applies the rectified linear activation.</summary>
    public VisionLayer ReLU() => new(Operation.ReLU, this, Channels, Height, Width);

    /// <summary>Applies the logistic activation.</summary>
    public VisionLayer Sigmoid() => new(Operation.Sigmoid, this, Channels, Height, Width);

    /// <summary>Multiplies each input by its logistic activation.</summary>
    public VisionLayer Swish() => new(Operation.Swish, this, Channels, Height, Width);

    /// <summary>Applies inverted dropout during training only.</summary>
    public VisionLayer Dropout(float rate)
    {
        if (!(rate >= 0 && rate < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(rate));
        }
        return new(Operation.Dropout, this, Channels, Height, Width, rate: rate);
    }

    /// <summary>Reduces non-overlapping square windows to their maxima, dropping incomplete edges.</summary>
    public VisionLayer MaxPool2D(int size = 2) => Pool(Operation.MaxPool, size);

    /// <summary>Max-pools with an explicit stride and symmetric padding that does not participate in the maximum.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Resampling.html"/>.</remarks>
    public VisionLayer MaxPool2D(int size, int stride, int padding)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        ArgumentOutOfRangeException.ThrowIfNegative(padding);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(padding, size / 2);
        return new(Operation.MaxPool, this, Channels, Extent(Height), Extent(Width), size, size, stride, padding);

        int Extent(int dim)
        {
            var available = checked(dim + 2 * padding - size);
            ArgumentOutOfRangeException.ThrowIfNegative(available, nameof(size));
            return available / stride + 1;
        }
    }

    /// <summary>Applies a fixed, zero-padded, depthwise 3-by-3 binomial blur without downsampling.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html"/>.</remarks>
    public VisionLayer Blur2D() =>
        new(Operation.Blur, this, Channels, Height, Width, 3, 3, padding: 1, groups: Channels);

    /// <summary>Averages non-overlapping square windows, dropping incomplete edges.</summary>
    public VisionLayer AveragePool2D(int size = 2) => Pool(Operation.AveragePool, size);

    VisionLayer Pool(Operation op, int size)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size);
        return new(op, this, Channels, Height / size, Width / size, size, size, size);
    }

    /// <summary>Averages each channel over its entire spatial extent.</summary>
    public VisionLayer GlobalAveragePool2D() =>
        new(Operation.AveragePool, this, Channels, 1, 1, Height, Width);

    /// <summary>Adds a residual branch with the same shape and image input.</summary>
    public VisionLayer Plus(VisionLayer other)
    {
        ArgumentNullException.ThrowIfNull(other);
        if (Channels != other.Channels || Height != other.Height || Width != other.Width || Root() != other.Root())
        {
            throw new ArgumentException("Residual branches need identical shapes and a shared input.", nameof(other));
        }
        return new(Operation.Add, this, Channels, Height, Width, skip: other);
    }

    /// <summary>Appends the other branch's channels after these channels for each image.</summary>
    /// <remarks>Both branches must share their input and spatial shape. See
    /// <see href="https://docs.nvidia.com/deeplearning/tensorrt/latest/"/>.</remarks>
    public VisionLayer Concat(VisionLayer other)
    {
        ArgumentNullException.ThrowIfNull(other);
        if (Height != other.Height || Width != other.Width || Root() != other.Root())
        {
            throw new ArgumentException("Concatenation requires equal spatial shapes and a shared input.", nameof(other));
        }
        return new(Operation.Concat, this, checked(Channels + other.Channels), Height, Width, skip: other);
    }

    VisionLayer Root()
    {
        var layer = this;
        while (layer.Source is not null)
        {
            layer = layer.Source;
        }
        return layer;
    }

    internal VisionLayer[] TopologicalOrder()
    {
        var seen = new HashSet<VisionLayer>();
        var layers = new List<VisionLayer>();
        Visit(this);
        return layers.ToArray();

        void Visit(VisionLayer layer)
        {
            if (!seen.Add(layer))
            {
                return;
            }
            if (layer.Source is not null)
            {
                Visit(layer.Source);
            }
            if (layer.Skip is not null)
            {
                Visit(layer.Skip);
            }
            layers.Add(layer);
        }
    }
}
