using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace CudaSharp.Vision;

/// <summary>Byte input layout before device-side conversion to normalized planar floats.</summary>
public enum ImageFormat
{
    /// <summary>Planar bits, least significant bit first, byte-aligned at each image.</summary>
    Bit1 = 1,
    /// <summary>One byte per value in CHW order, including single-channel grayscale.</summary>
    Planar8 = 2,
    /// <summary>Interleaved B, G, R bytes converted to B, G, R planes in the same order.</summary>
    Bgr24 = 3,
    /// <summary>Interleaved BGR bytes decoded to RGB planes with the ImageNet mean and standard deviation.</summary>
    ImageNetBgr24 = 4
}

/// <summary>Contiguous images and one zero-based class index per image. No row padding.</summary>
public readonly record struct ImageBatch(ReadOnlyMemory<byte> Images, ReadOnlyMemory<int> Labels)
{
    /// <summary>Returns a view of a contiguous range of samples without copying pixels or labels.</summary>
    public ImageBatch Slice(int start, int count)
    {
        var stride = ImageBytes;
        var labels = Labels.Slice(start, count);
        return new(Images.Slice(start * stride, count * stride), labels);
    }

    internal int ImageBytes => Labels.Length > 0 && Images.Length > 0 && Images.Length % Labels.Length == 0
        ? Images.Length / Labels.Length
        : throw new ArgumentException("Expected one fixed-size image per label.");

    /// <summary>Thresholds planar bytes at 128, padding the last byte of each image with zero bits.</summary>
    public ImageBatch PackBits()
    {
        var size = ImageBytes;
        var stride = (size - 1) / 8 + 1;
        var packed = new byte[checked(Labels.Length * stride)];
        if (size % 8 == 0)
        {
            Pack(Images.Span, packed);
        }
        else
        {
            for (var i = 0; i < Labels.Length; ++i)
            {
                Pack(Images.Span.Slice(i * size, size), packed.AsSpan(i * stride, stride));
            }
        }
        return new(packed, Labels);

        static void Pack(ReadOnlySpan<byte> source, Span<byte> destination)
        {
            var i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                for (; i <= source.Length - Vector256<byte>.Count; i += Vector256<byte>.Count)
                {
                    var pixels = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(source), (nuint)i);
                    BinaryPrimitives.WriteUInt32LittleEndian(destination[(i / 8)..], pixels.ExtractMostSignificantBits());
                }
            }
            for (; i < source.Length; ++i)
            {
                destination[i / 8] |= (byte)((source[i] >> 7) << (i % 8));
            }
        }
    }
}

/// <summary>Fills exactly one image and label per index, in order. Augmentation is disabled when random is null.</summary>
/// <remarks>The buffers belong to the caller and must not be retained. Finish all writes before returning.
/// For reproducible training, use only the supplied random stream. Assign per-image seeds in batch order
/// before dispatching parallel work; never draw from the shared stream on worker threads.
/// See <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory"/>.</remarks>
public delegate void ImageBatchReader(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, Random? random);

/// <summary>Reads consecutive batches in the index order supplied when opening a stream.
/// Dispose releases any outstanding reads, including when an epoch stops early.</summary>
/// <remarks>Only write to the supplied <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory">pinned buffers</see>
/// during the call. Prefetch encoded data, not random transforms, so scheduling cannot affect replay.</remarks>
public interface IImageBatchStream : IDisposable
{
    /// <summary>Consumes one ordered sample per label. A null random stream means evaluation.</summary>
    void ReadBatch(Span<byte> images, Span<int> labels, Random? random);
}

/// <summary>Random-access classification samples with an explicit encoded layout and independent height and width.</summary>
/// <remarks>Readers write directly into the trainer's <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory">pinned buffers</see>.</remarks>
public sealed class ImageDataset
{
    readonly ImageBatchReader _read;
    readonly (int Start, int Length)[]? _shuffleGroups;
    readonly Func<ReadOnlyMemory<int>, IImageBatchStream>? _open;

    /// <summary>Describes a split backed by a synchronous reader, for example a parallel image decoder.</summary>
    public ImageDataset(int count, ImageFormat format, int channels, int height, int width, ImageBatchReader read)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentNullException.ThrowIfNull(read);
        if (!Enum.IsDefined(format) || (format is ImageFormat.Bgr24 or ImageFormat.ImageNetBgr24 && channels != 3))
        {
            throw new ArgumentException("Expected a valid format and compatible channel count.", nameof(format));
        }
        Count = count;
        Format = format;
        Channels = channels;
        Height = height;
        Width = width;
        var elements = checked(channels * height * width);
        ImageBytes = EncodedSize(format, elements);
        _read = read;
    }

    /// <summary>Describes consecutive groups of samples that share an expensive read, such as a
    /// compressed row group. Training shuffles groups and then samples within each group, without
    /// changing batch sizes. The positive group sizes must sum to the sample count. The stream may
    /// use the supplied index order for read-ahead until disposal.</summary>
    public ImageDataset(int count, ImageFormat format, int channels, int height, int width,
        ReadOnlySpan<int> shuffleGroupSizes, Func<ReadOnlyMemory<int>, IImageBatchStream> open)
        : this(count, format, channels, height, width, (indices, images, labels, random) =>
        {
            using var stream = open(indices);
            stream.ReadBatch(images, labels, random);
        })
    {
        ArgumentNullException.ThrowIfNull(open);
        _open = open;
        _shuffleGroups = new (int, int)[shuffleGroupSizes.Length];
        var start = 0;
        for (var i = 0; i < shuffleGroupSizes.Length; ++i)
        {
            var size = shuffleGroupSizes[i];
            if (size <= 0 || size > count - start)
            {
                throw new ArgumentOutOfRangeException(nameof(shuffleGroupSizes));
            }
            _shuffleGroups[i] = (start, size);
            start += size;
        }
        if (start != count)
        {
            throw new ArgumentException("Shuffle groups must cover the dataset.", nameof(shuffleGroupSizes));
        }
    }

    internal IImageBatchStream? OpenStream(ReadOnlyMemory<int> order) => _open?.Invoke(order);

    internal void Shuffle(Span<int> order, Random random)
    {
        if (_shuffleGroups == null)
        {
            ShuffleRange(order, 0, random);
            return;
        }
        var groups = _shuffleGroups.AsSpan().ToArray();
        random.Shuffle(groups);
        foreach (var (start, length) in groups)
        {
            ShuffleRange(order[..length], start, random);
            order = order[length..];
        }
    }

    internal void ShuffleForSampling(Span<int> order, Random random, bool groupLocal)
    {
        if (!groupLocal || _shuffleGroups is not { Length: > 1 })
        {
            ShuffleRange(order, 0, random);
            return;
        }
        Shuffle(order, random);
        // Start at a random image, not a group boundary: even short groups then have
        // the same per-image inclusion probability for any fixed prefix length.
        var start = random.Next(order.Length);
        order[..start].Reverse();
        order[start..].Reverse();
        order.Reverse();
    }

    // Stable counting sort makes each selected group a single read, including duplicates.
    internal void GroupDraws(Span<int> order, Random random)
    {
        if (_shuffleGroups is not { Length: > 1 } groups)
        {
            return;
        }
        var lookup = ArrayPool<int>.Shared.Rent(Count);
        var grouped = ArrayPool<int>.Shared.Rent(order.Length);
        try
        {
            var ids = new int[groups.Length];
            var offsets = new int[groups.Length];
            for (var i = 0; i < groups.Length; ++i)
            {
                var (start, length) = groups[i];
                lookup.AsSpan(start, length).Fill(i);
                ids[i] = i;
            }
            foreach (var index in order)
            {
                ++offsets[lookup[index]];
            }
            random.Shuffle(ids);
            var offset = 0;
            foreach (var id in ids)
            {
                var length = offsets[id];
                offsets[id] = offset;
                offset += length;
            }
            foreach (var index in order)
            {
                grouped[offsets[lookup[index]]++] = index;
            }
            grouped.AsSpan(0, order.Length).CopyTo(order);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(lookup);
            ArrayPool<int>.Shared.Return(grouped);
        }
    }

    internal static void ShuffleRange(Span<int> indices, int start, Random random)
    {
        for (var i = 0; i < indices.Length; ++i)
        {
            indices[i] = start + i;
        }
        random.Shuffle(indices);
    }

    public int Count { get; }
    public ImageFormat Format { get; }
    public int Channels { get; }
    public int Height { get; }
    public int Width { get; }
    public int ImageBytes { get; }

    internal static int EncodedSize(ImageFormat format, int elements) =>
        format == ImageFormat.Bit1 ? (elements - 1) / 8 + 1 : elements;

    /// <summary>Wraps existing encoded data without copying it. Keep its backing memory intact while in use.</summary>
    public static ImageDataset FromMemory(ImageBatch data, ImageFormat format, int channels, int height, int width)
    {
        var stride = data.ImageBytes;
        var dataset = new ImageDataset(data.Labels.Length, format, channels, height, width, Read);
        if (stride != dataset.ImageBytes)
        {
            throw new ArgumentException("The sample size does not match the encoded layout.", nameof(data));
        }
        return dataset;

        void Read(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, Random? random)
        {
            var order = indices.Span;
            var source = data.Images.Span;
            var targets = data.Labels.Span;
            if (IsContiguous(order))
            {
                targets.Slice(order[0], labels.Length).CopyTo(labels);
                source.Slice(order[0] * stride, images.Length).CopyTo(images);
                return;
            }
            for (var i = 0; i < order.Length; ++i)
            {
                var j = order[i];
                labels[i] = targets[j];
                source.Slice(j * stride, stride).CopyTo(images.Slice(i * stride, stride));
            }
        }

        static bool IsContiguous(ReadOnlySpan<int> indices)
        {
            for (var i = 1; i < indices.Length; ++i)
            {
                if (indices[i] != indices[0] + i)
                {
                    return false;
                }
            }
            return true;
        }
    }

    /// <summary>Reads a batch into caller-provided storage. Omit random for deterministic evaluation.</summary>
    public void ReadBatch(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, Random? random = null)
    {
        if (indices.IsEmpty || indices.Length != labels.Length || images.Length != checked(indices.Length * ImageBytes) ||
            indices.Span.ContainsAnyExceptInRange(0, Count - 1))
        {
            throw new ArgumentException("Invalid image index or destination length.", nameof(indices));
        }
        _read(indices, images, labels, random);
    }
}
