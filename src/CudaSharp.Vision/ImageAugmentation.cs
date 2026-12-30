using System;
using System.Runtime.InteropServices;

namespace CudaSharp.Vision;

/// <summary>Training-only spatial transforms applied during device-side image decoding.
/// The same crop and flip apply to every channel. The default value leaves images unchanged.</summary>
/// <remarks>Only the sampled offsets travel with the original pixels in the
/// <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory">pinned batch</see>.</remarks>
public readonly record struct ImageAugmentation
{
    /// <summary>Randomly crops back to the original size after reflection padding, then optionally
    /// flips horizontally with probability one half. Padding must be smaller than both spatial dimensions.</summary>
    public ImageAugmentation(int padding = 0, bool horizontalFlip = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(padding);
        Padding = padding;
        HorizontalFlip = horizontalFlip;
    }

    /// <summary>Reflection padding in pixels on each side, excluding the border pixel.</summary>
    public int Padding { get; }

    /// <summary>Whether left-right reflections are allowed.</summary>
    public bool HorizontalFlip { get; }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct Transform(int X, int Y, int Flip)
    {
    }

    internal Action<Span<Transform>>? CreateSampler(int seed)
    {
        if (this == default)
        {
            return null;
        }
        // Keep the reader's own random draws independent of device transforms.
        var random = new Random(seed ^ 0x374B93D5);
        var policy = this;
        return transforms => policy.Sample(random, transforms);
    }

    void Sample(Random random, Span<Transform> transforms)
    {
        foreach (ref var transform in transforms)
        {
            var x = Padding == 0 ? 0 : random.Next(-Padding, Padding + 1);
            var y = Padding == 0 ? 0 : random.Next(-Padding, Padding + 1);
            transform = new(x, y, HorizontalFlip ? random.Next(2) : 0);
        }
    }
}
