using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using CudaSharp.Vision;
using Microsoft.Win32.SafeHandles;
using OpenCvSharp;
using Parquet;
using Parquet.Schema;

namespace CudaSharp.Mnist;

sealed partial class ImageNetDataset
{
    readonly record struct BitmapEntry(long Offset, int Width, int Height)
    {
        internal int Bytes => checked(Width * Height * 3);
    }

    sealed record BitmapGroup(string Path, BitmapEntry[] Entries);

    const string BitmapFormat = "CudaSharp.BGR24.v1";

    // One file per source shard: source identity, dimensions in original row order, then tightly
    // packed top-down BGR24 pixels. Filtering and holdouts never change the physical row numbers.
    static async Task<BitmapGroup[]> OpenBitmapsAsync(ParquetReader reader, DataField bytes, string path,
        int count, string directory, int size, CancellationToken token)
    {
        var source = new FileInfo(path);
        var file = Path.Combine(directory, Path.GetFileNameWithoutExtension(path) + ".bgr24");
        if (!File.Exists(file))
        {
            var start = Stopwatch.GetTimestamp();
            var temporary = $"{file}.{Guid.NewGuid():N}.partial";
            try
            {
                await WriteBitmapShardAsync(reader, bytes, source, count, temporary, size, token);
                token.ThrowIfCancellationRequested();
                File.Move(temporary, file);
                var elapsed = Stopwatch.GetElapsedTime(start);
                Console.WriteLine($"Cached {Path.GetFileName(file)}: {count:N0} images in {elapsed.TotalSeconds:F2} s");
            }
            finally
            {
                File.Delete(temporary);
            }
        }

        using var input = File.OpenRead(file);
        using var header = new BinaryReader(input);
        var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        if (header.ReadString() != BitmapFormat || !header.ReadString().Equals(source.FullName, comparison) ||
            header.ReadInt64() != source.Length || header.ReadInt64() != source.LastWriteTimeUtc.Ticks ||
            header.ReadInt32() != size || header.ReadInt32() != count)
        {
            throw new InvalidDataException($"Stale bitmap cache '{file}'. Remove this shard to rebuild it.");
        }
        var position = input.Position + 2L * sizeof(int) * count;
        var groups = new BitmapGroup[reader.RowGroupCount];
        for (var j = 0; j < groups.Length; ++j)
        {
            using var rows = reader.OpenRowGroupReader(j);
            var entries = new BitmapEntry[checked((int)rows.RowCount)];
            for (var i = 0; i < entries.Length; ++i)
            {
                var width = header.ReadInt32();
                var height = header.ReadInt32();
                if (Math.Min(width, height) <= 0 || Math.Min(width, height) > size || Math.Max(width, height) > 2L * size)
                {
                    throw new InvalidDataException($"Invalid bitmap dimensions in '{file}' group {j} row {i}.");
                }
                var entry = new BitmapEntry(position, width, height);
                entries[i] = entry;
                position = checked(position + entry.Bytes);
            }
            groups[j] = new(file, entries);
        }
        if (position != input.Length)
        {
            throw new InvalidDataException($"Incorrect bitmap cache length for '{file}'. Remove this shard to rebuild it.");
        }
        return groups;
    }

    static async Task WriteBitmapShardAsync(ParquetReader reader, DataField bytes, FileInfo source,
        int count, string temporary, int size, CancellationToken token)
    {
        using var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        using var writer = new BinaryWriter(output);
        writer.Write(BitmapFormat);
        writer.Write(source.FullName);
        writer.Write(source.Length);
        writer.Write(source.LastWriteTimeUtc.Ticks);
        writer.Write(size);
        writer.Write(count);
        var index = output.Position;
        output.Position += 2L * sizeof(int) * count;
        var dimensions = new Size[count];
        var offset = 0;
        for (var j = 0; j < reader.RowGroupCount; ++j)
        {
            using var rows = reader.OpenRowGroupReader(j);
            var group = new ParquetGroup(source.FullName, j);
            var images = await ReadColumnAsync<ReadOnlyMemory<byte>>(rows, bytes, group, token);
            WriteBitmaps(output, images, dimensions, offset, size, source.FullName, token);
            offset += images.Length;
        }
        if (offset != count)
        {
            throw new InvalidDataException($"Inconsistent row count in '{source.FullName}'.");
        }
        output.Position = index;
        foreach (var dimension in dimensions)
        {
            writer.Write(dimension.Width);
            writer.Write(dimension.Height);
        }
    }

    static void WriteBitmaps(FileStream output, ReadOnlyMemory<byte>[] images, Size[] dimensions,
        int offset, int size, string path, CancellationToken token)
    {
        var batch = new Mat?[64];
        for (var start = 0; start < images.Length; start += batch.Length)
        {
            token.ThrowIfCancellationRequested();
            var count = Math.Min(batch.Length, images.Length - start);
            try
            {
                Parallel.For(0, count, i =>
                {
                    var row = start + i;
                    var image = Cv2.ImDecode(images[row].Span, ImreadModes.Color);
                    batch[i] = image;
                    if (image.Empty() || image.Type() != MatType.CV_8UC3)
                    {
                        throw new InvalidDataException($"Cannot decode '{path}' row {offset + row} as BGR24.");
                    }
                    var shorter = Math.Min(image.Rows, image.Cols);
                    var longer = Math.Max(image.Rows, image.Cols);
                    var scale = Math.Min((double)size / shorter, 2.0 * size / longer);
                    if (scale < 1)
                    {
                        var target = new Size(Math.Max(1, (int)Math.Round(image.Cols * scale)),
                            Math.Max(1, (int)Math.Round(image.Rows * scale)));
                        Cv2.Resize(image, image, target, 0, 0, InterpolationFlags.Area);
                    }
                    dimensions[offset + row] = image.Size();
                });
                for (var i = 0; i < count; ++i)
                {
                    output.Write(MemoryMarshal.AsBytes(batch[i]!.AsSpan<Vec3b>()));
                }
            }
            finally
            {
                for (var i = 0; i < count; ++i)
                {
                    batch[i]?.Dispose();
                    batch[i] = null;
                }
            }
        }
    }

    sealed class BitmapImages(ImageNetDataset dataset, int size, ReadOnlyMemory<int> order) : IImageBatchStream
    {
        readonly Dictionary<string, SafeFileHandle> _files = new(StringComparer.Ordinal);
        int _start;

        public void ReadBatch(Span<byte> images, Span<int> labels, Random? random)
        {
            var indices = order.Slice(_start, labels.Length);
            // Finish opening files before the parallel readers access the dictionary.
            foreach (var index in indices.Span)
            {
                var path = dataset._samples[index].Group!.Bitmaps!.Path;
                if (!_files.ContainsKey(path))
                {
                    _files.Add(path, File.OpenHandle(path, options: FileOptions.RandomAccess | FileOptions.Asynchronous));
                }
            }
            dataset.ReadBatch(indices, images, labels, size, random, bitmaps: this);
            _start += labels.Length;
        }

        internal unsafe void Read(Sample sample, Span<byte> destination, Random? random)
        {
            var group = sample.Group!.Bitmaps!;
            var entry = group.Entries[sample.Row];
            var buffer = ArrayPool<byte>.Shared.Rent(entry.Bytes);
            try
            {
                ReadExactly(_files[group.Path], buffer.AsSpan(0, entry.Bytes), entry.Offset);
                fixed (byte* pixels = buffer)
                {
                    using var image = Mat.WrapPixelData(entry.Height, entry.Width, MatType.CV_8UC3, (IntPtr)pixels);
                    Resize(image, destination, size, random);
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
        }

        public void Dispose()
        {
            foreach (var file in _files.Values)
            {
                file.Dispose();
            }
        }
    }
}
