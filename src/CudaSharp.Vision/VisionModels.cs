using System;
using static CudaSharp.Vision.Layers;

namespace CudaSharp.Vision;

/// <summary>Image classifiers with a single input and one logit per class.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html"/>.</remarks>
public static class VisionModels
{
    /// <summary>Small two-block classifier used by the CudaSharp MNIST benchmark.</summary>
    public static VisionLayer Compact(VisionLayer input, int classes) =>
        input.Apply(Compact(classes));

    /// <summary>Creates the compact MNIST classifier without binding its input dimensions.</summary>
    public static VisionModule Compact(int classes) => Sequential(
        Conv2D(12, 5), ReLU(), MaxPool2D(),
        Conv2D(32), ReLU(), MaxPool2D(), BatchNorm(), Dense(classes));

    /// <summary>Small padded Fashion-MNIST CNN with pooled normalization and a regularized head.
    /// See <see href="https://github.com/zalandoresearch/fashion-mnist#benchmark"/>.</summary>
    public static VisionLayer Fashion(VisionLayer input, int classes) =>
        input.Apply(Fashion(classes));

    /// <summary>Creates the small padded Fashion-MNIST classifier.</summary>
    public static VisionModule Fashion(int classes) => Sequential(
        ConvPool(16), ConvPool(32), Dropout(0.2f), Dense(classes));

    static VisionModule ConvPool(int channels) =>
        Sequential(Conv2D(channels, padding: 1), ReLU(), MaxPool2D(), BatchNorm());

    /// <summary>Creates the width-reduced Airbench classifier for square inputs.</summary>
    public static VisionModule AirbenchSmall(int classes) => input => AirbenchSmall(input, classes);

    /// <summary>Width-reduced <see href="https://github.com/hiverge/cifar10-speedrun"/> groups.
    /// Uses a learned stem rather than precomputed whitening and a single classification head.</summary>
    public static VisionLayer AirbenchSmall(VisionLayer input, int classes)
    {
        var x = input.Conv2D(12, 2).Swish();
        foreach (var channels in new[] { 16, 64, 64 })
        {
            x = x.Conv2D(channels, padding: 1, bias: false).MaxPool2D().BatchNorm().Swish()
                .Conv2D(channels, padding: 1, bias: false).BatchNorm().Swish();
        }
        if (x.Height != x.Width)
        {
            throw new ArgumentException("Airbench needs a square final feature map.", nameof(input));
        }
        return x.MaxPool2D(x.Width).Dense(classes, bias: false);
    }

    /// <summary>Three-stage CIFAR-100 classifier. Keeps the
    /// <see href="https://github.com/MarioPaerle/Cifar100Speedrun"/> residual block at low resolution.</summary>
    public static VisionLayer CifarResNet(VisionLayer input, int classes) =>
        input.Apply(CifarResNet(classes));

    /// <summary>Creates a three-stage classifier with a low-resolution residual block.</summary>
    public static VisionModule CifarResNet(int classes) => Sequential(
        ConvPool(24), ConvPool(48), ConvPool(96),
        Residual(Sequential(
            Conv2D(96, padding: 1, bias: false), BatchNorm(), ReLU(),
            Conv2D(96, padding: 1, bias: false), BatchNorm())),
        ReLU(), Dropout(0.2f), Dense(classes));

    /// <summary>Reduces 64x64 inputs with a learned stem before the low-resolution residual classifier.</summary>
    public static VisionLayer TinyImageNet(VisionLayer input, int classes) =>
        input.Apply(TinyImageNet(classes));

    /// <summary>Creates a residual classifier with an extra stage for Tiny ImageNet.</summary>
    public static VisionModule TinyImageNet(int classes) => Sequential(ConvPool(12), CifarResNet(classes));

    /// <summary>Creates the ImageNet ResNet-18 with the fixed anti-aliasing filters used by FFCV.</summary>
    /// <remarks>See <see href="https://github.com/libffcv/ffcv-imagenet"/> and the
    /// <see href="https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html">CUDA convolution guide</see>.</remarks>
    public static VisionModule FfcvResNet18(int classes) => input =>
    {
        var x = input.Conv2D(64, 7, 2, 3, bias: false).BatchNorm().ReLU().MaxPool2D(3, 2, 1);
        foreach (var channels in new[] { 64, 128, 256, 512 })
        {
            var stride = x.Channels == channels ? 1 : 2;
            x = Block(x, channels, stride);
            x = Block(x, channels, 1);
        }
        return x.GlobalAveragePool2D().Dense(classes);

        static VisionLayer Block(VisionLayer input, int channels, int stride)
        {
            var source = stride == 1 ? input : input.Blur2D();
            var branch = source.Conv2D(channels, 3, stride, 1, bias: false).BatchNorm().ReLU()
                .Conv2D(channels, 3, padding: 1, bias: false).BatchNorm();
            var skip = stride == 1 ? input : source.Conv2D(channels, 1, stride, bias: false).BatchNorm();
            return branch.Plus(skip).ReLU();
        }
    };

    /// <summary>Creates MobileNetV4 Conv Small with an input-dependent stem stride.</summary>
    public static VisionModule MobileNetV4Small(int classes, int divisor = 1) =>
        input => MobileNetV4Small(input, classes, divisor);

    /// <summary>MobileNetV4 Conv Small with configurable channel divisor and a stride-one first
    /// stage on tiny images. See <see href="https://arxiv.org/abs/2404.10518"/>.</summary>
    /// <remarks>Depthwise normalization uses a larger epsilon to limit amplification of rarely active channels.</remarks>
    public static VisionLayer MobileNetV4Small(VisionLayer input, int classes, int divisor = 1)
    {
        if (divisor is not (1 or 2 or 4))
        {
            throw new ArgumentOutOfRangeException(nameof(divisor));
        }
        var x = Conv(input, 32, 3, Math.Min(input.Width, input.Height) <= 64 ? 1 : 2);
        x = Conv(Conv(x, 32, 3, 2), 32, 1, 1);
        x = Conv(Conv(x, 96, 3, 2), 64, 1, 1);
        x = Bottleneck(x, 96, 3, 5, 5, 2);
        x = x.Apply(Repeat(4, block => Bottleneck(block, 96, 2, 0, 3)));
        x = Bottleneck(x, 96, 4, 3, 0);
        x = Bottleneck(x, 128, 6, 3, 3, 2);
        x = Bottleneck(x, 128, 4, 5, 5);
        x = Bottleneck(x, 128, 4, 0, 5);
        x = Bottleneck(x, 128, 3, 0, 5);
        x = Bottleneck(x, 128, 4, 0, 3);
        x = Bottleneck(x, 128, 4, 0, 3);
        x = Conv(x, 960, 1, 1).GlobalAveragePool2D();
        return Normalize(x.Dense(1280 / divisor, bias: false)).ReLU().Dense(classes);

        VisionLayer Conv(VisionLayer from, int channels, int kernel, int stride) =>
            Normalize(from.Conv2D(channels / divisor, kernel, stride, kernel / 2, bias: false)).ReLU();

        VisionLayer Bottleneck(VisionLayer from, int channels, int expansion, int first, int middle, int stride = 1)
        {
            var branch = first == 0 ? from : Depthwise(from, first, 1);
            branch = Normalize(branch.Conv2D(from.Channels * expansion, 1, bias: false)).ReLU();
            if (middle != 0)
            {
                branch = Depthwise(branch, middle, stride).ReLU();
            }
            branch = Normalize(branch.Conv2D(channels / divisor, 1, bias: false));
            return stride == 1 && from.Channels == branch.Channels ? branch.Plus(from) : branch;
        }

        // Sparse depthwise channels can have near-zero running variance, even when they fire at inference.
        static VisionLayer Depthwise(VisionLayer from, int kernel, int stride) =>
            Normalize(from.Conv2D(from.Channels, kernel, stride, kernel / 2, groups: from.Channels, bias: false),
                epsilon: 0.1f);

        static VisionLayer Normalize(VisionLayer layer, float epsilon = 0.001f) =>
            layer.BatchNorm(updateRate: 0.01f, epsilon);
    }

    /// <summary>Creates a ViT-Tiny classifier with 12 blocks, width 192 and three heads.</summary>
    /// <remarks>Uses learned patch positions and mean pooling. See <see href="https://arxiv.org/abs/2204.07118"/>
    /// and <see href="https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Attention.html"/>.</remarks>
    public static VisionModule ViTTiny(int classes, int patchSize = 16) =>
        input => VisionTransformer(input, classes, patchSize, width: 192, heads: 3);

    /// <summary>Creates a ViT-Small classifier with 12 blocks, width 384 and six heads.</summary>
    /// <remarks>Uses learned patch positions and mean pooling. See <see href="https://arxiv.org/abs/2204.07118"/>
    /// and <see href="https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Attention.html"/>.</remarks>
    public static VisionModule ViTSmall(int classes, int patchSize = 16) =>
        input => VisionTransformer(input, classes, patchSize, width: 384, heads: 6);

    static VisionLayer VisionTransformer(VisionLayer input, int classes, int patchSize, int width, int heads)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(patchSize);
        if (input.Height % patchSize != 0 || input.Width % patchSize != 0)
        {
            throw new ArgumentException("The ViT patch size must divide both input dimensions.", nameof(patchSize));
        }
        var x = input.Conv2D(width, patchSize, patchSize).PositionEmbedding();
        for (var i = 0; i < 12; ++i)
        {
            var qkv = x.LayerNorm().Conv2D(3 * width, 1);
            x = qkv.ScaledDotProductAttention(heads).Conv2D(width, 1).Plus(x);
            var mlp = x.LayerNorm().Conv2D(4 * width, 1).Gelu().Conv2D(width, 1);
            x = mlp.Plus(x);
        }
        return x.LayerNorm().GlobalAveragePool2D().Dense(classes);
    }

    /// <summary>The <see href="https://github.com/tuomaso/train_mnist_fast"/> one-epoch CNN.</summary>
    public static VisionLayer FastMnist(VisionLayer input, int classes) =>
        input.Apply(FastMnist(classes));

    /// <summary>Creates the one-epoch CNN with a hidden dense layer.</summary>
    public static VisionModule FastMnist(int classes) => Sequential(
        // ReLU commutes with max pooling; this ordering allows convolution fusion.
        Conv2D(24, 5), ReLU(), MaxPool2D(),
        Conv2D(32), ReLU(), MaxPool2D(), Dense(256), ReLU(), Dense(classes));
}
