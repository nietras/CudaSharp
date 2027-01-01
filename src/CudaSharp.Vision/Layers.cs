using System;

namespace CudaSharp.Vision;

/// <summary>A reusable graph builder. Applying it creates layers, not shared weights. To share an
/// activation across branches, reuse the same <see cref="VisionLayer"/> instance.</summary>
/// <remarks>Builders run before <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graph</see>
/// capture, never on individual batches.</remarks>
public delegate VisionLayer VisionModule(VisionLayer input);

/// <summary>Composable layers with inferred input sizes. Import with <c>using static CudaSharp.Vision.Layers;</c>.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html"/>.</remarks>
/// <example>
/// <code>
/// var block = Sequential(Conv2D(32, padding: 1), BatchNorm(), ReLU());
/// var model = Sequential(block, MaxPool2D(), Residual(block), GlobalAveragePool2D(), Dense(10));
/// using var trainer = model.Compile(train, batchSize: 128);
/// var best = trainer.FitImages(train, validation, epochs: 5, peakRate: 0.003f);
/// var metrics = trainer.EvaluateImages(test);
/// </code>
/// </example>
public static class Layers
{
    /// <summary>Chains layers or custom C# builders in declaration order.</summary>
    public static VisionModule Sequential(params ReadOnlySpan<VisionModule> layers)
    {
        if (layers.IsEmpty)
        {
            throw new ArgumentException("Expected at least one layer.", nameof(layers));
        }
        var modules = layers.ToArray();
        foreach (var module in modules)
        {
            ArgumentNullException.ThrowIfNull(module, nameof(layers));
        }
        return input =>
        {
            foreach (var module in modules)
            {
                input = input.Apply(module);
            }
            return input;
        };
    }

    /// <summary>Builds consecutive copies of a block, each with its own parameters.</summary>
    public static VisionModule Repeat(int count, VisionModule block)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        ArgumentNullException.ThrowIfNull(block);
        return input =>
        {
            for (var i = 0; i < count; ++i)
            {
                input = input.Apply(block);
            }
            return input;
        };
    }

    /// <summary>Passes the input through unchanged, for example as a branch of <see cref="Concat"/>.</summary>
    /// <remarks>Adds no <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">graph</see> nodes.</remarks>
    public static VisionModule Identity() => static x => x;

    /// <summary>Applies each branch to the same input and concatenates the results in channel order.
    /// Branches may have different channel counts but must have equal spatial dimensions.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/deeplearning/tensorrt/latest/"/>.</remarks>
    /// <example>
    /// <code>
    /// var grow = Concat(Identity(), Sequential(BatchNorm(), ReLU(), Conv2D(12, padding: 1)));
    /// var model = Sequential(Conv2D(24, padding: 1), Repeat(4, grow), GlobalAveragePool2D(), Dense(10));
    /// </code>
    /// </example>
    public static VisionModule Concat(params ReadOnlySpan<VisionModule> branches)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(branches.Length, 2, nameof(branches));
        var modules = branches.ToArray();
        foreach (var module in modules)
        {
            ArgumentNullException.ThrowIfNull(module, nameof(branches));
        }
        return input =>
        {
            var result = input.Apply(modules[0]);
            for (var i = 1; i < modules.Length; ++i)
            {
                var branch = input.Apply(modules[i]);
                result = result.Concat(branch);
            }
            return result;
        };
    }

    /// <summary>Adds a block to its input or to a projection of the same input. Shapes must agree.</summary>
    public static VisionModule Residual(VisionModule block, VisionModule? projection = null)
    {
        ArgumentNullException.ThrowIfNull(block);
        return input =>
        {
            var skip = projection == null ? input : input.Apply(projection);
            var branch = input.Apply(block);
            return skip.Plus(branch);
        };
    }

    /// <summary>Creates a square convolution. Input channels are inferred from the previous layer.</summary>
    public static VisionModule Conv2D(int channels, int kernelSize = 3, int stride = 1, int padding = 0,
        int groups = 1, bool bias = true) =>
        x => x.Conv2D(channels, kernelSize, stride, padding, groups, bias);

    /// <summary>Applies one independent spatial filter per input channel.</summary>
    public static VisionModule DepthwiseConv2D(int kernelSize = 3, int stride = 1, int padding = 0, bool bias = true) =>
        x => x.Conv2D(x.Channels, kernelSize, stride, padding, groups: x.Channels, bias: bias);

    /// <summary>Flattens each sample and projects it to the requested number of outputs.</summary>
    public static VisionModule Dense(int outputs, bool bias = true) => x => x.Dense(outputs, bias);

    /// <summary>Normalizes each channel with moving statistics for inference.</summary>
    public static VisionModule BatchNorm(float updateRate = 0.1f) => x => x.BatchNorm(updateRate);

    /// <summary>Normalizes each channel using a positive epsilon added to the variance.</summary>
    public static VisionModule BatchNorm(float updateRate, float epsilon) => x => x.BatchNorm(updateRate, epsilon);

    /// <summary>Applies rectified linear activation.</summary>
    public static VisionModule ReLU() => static x => x.ReLU();

    /// <summary>Applies logistic activation.</summary>
    public static VisionModule Sigmoid() => static x => x.Sigmoid();

    /// <summary>Multiplies the input by its logistic activation.</summary>
    public static VisionModule Swish() => static x => x.Swish();

    /// <summary>Applies inverted dropout during training only.</summary>
    public static VisionModule Dropout(float rate) => x => x.Dropout(rate);

    /// <summary>Max-pools non-overlapping square windows.</summary>
    public static VisionModule MaxPool2D(int size = 2) => x => x.MaxPool2D(size);

    /// <summary>Average-pools non-overlapping square windows.</summary>
    public static VisionModule AveragePool2D(int size = 2) => x => x.AveragePool2D(size);

    /// <summary>Averages each channel over its entire spatial extent.</summary>
    public static VisionModule GlobalAveragePool2D() => static x => x.GlobalAveragePool2D();

    /// <summary>Infers the graph from the dataset shape without reading samples or initializing CUDA.</summary>
    public static VisionLayer Bind(this VisionModule model, ImageDataset dataset)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(dataset);
        return VisionLayer.Input(dataset.Channels, dataset.Height, dataset.Width).Apply(model);
    }

    /// <summary>Builds a classifier with one logit per class. The returned trainer owns its device resources.</summary>
    public static VisionTrainer Compile(this VisionModule model, ImageDataset dataset, int batchSize,
        int seed = 42, int deviceOrdinal = 0, bool fuse = true) =>
        model.Compile(dataset, batchSize, AdamW.Default, VisionPrecision.Float32, seed, deviceOrdinal, fuse);

    /// <summary>Builds a classifier with default AdamW and the specified feature precision.</summary>
    public static VisionTrainer Compile(this VisionModule model, ImageDataset dataset, int batchSize,
        VisionPrecision precision, int seed = 42, int deviceOrdinal = 0, bool fuse = true) =>
        model.Compile(dataset, batchSize, AdamW.Default, precision, seed, deviceOrdinal, fuse);

    /// <summary>Compiles a classifier and a chosen optimizer, inferring the input shape without reading samples.</summary>
    public static VisionTrainer Compile(this VisionModule model, ImageDataset dataset, int batchSize,
        Optimizer optimizer, int seed = 42, int deviceOrdinal = 0, bool fuse = true) =>
        model.Compile(dataset, batchSize, optimizer, VisionPrecision.Float32, seed, deviceOrdinal, fuse);

    /// <summary>Compiles a classifier with the specified optimizer and feature precision.</summary>
    public static VisionTrainer Compile(this VisionModule model, ImageDataset dataset, int batchSize,
        Optimizer optimizer, VisionPrecision precision, int seed = 42, int deviceOrdinal = 0, bool fuse = true)
    {
        var output = model.Bind(dataset);
        return new VisionTrainer(output, batchSize, optimizer, precision, seed: seed, deviceOrdinal: deviceOrdinal,
            fuse: fuse);
    }
}
