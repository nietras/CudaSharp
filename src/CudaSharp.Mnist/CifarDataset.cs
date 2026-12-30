using System;
using System.Collections.Generic;
using System.Formats.Tar;
using System.IO;
using System.IO.Compression;
using System.Threading.Tasks;
using CudaSharp.Vision;

namespace CudaSharp.Mnist;

// https://www.cs.toronto.edu/~kriz/cifar.html (binary editions, RGB planes in CHW order).
static class CifarDataset
{
    const int Pixels = 3 * 32 * 32;
    const string BaseUrl = "https://cave.cs.toronto.edu/kriz/";

    internal static async Task<(ImageBatch Train, ImageBatch Test)> Load(string directory, int classes)
    {
        var hash = classes switch
        {
            10 => "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
            100 => "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec",
            _ => throw new ArgumentOutOfRangeException(nameof(classes))
        };
        var path = await DatasetCache.Archive(directory, $"{BaseUrl}cifar-{classes}-binary.tar.gz", hash);
        using var file = File.OpenRead(path);
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        using var tar = new TarReader(gzip);
        var images = GC.AllocateUninitializedArray<byte>(60_000 * Pixels);
        var labels = new int[60_000];
        var files = new Dictionary<string, (int Start, int Count)>(StringComparer.Ordinal);
        if (classes == 10)
        {
            for (var i = 0; i < 5; ++i)
            {
                files.Add($"cifar-10-batches-bin/data_batch_{i + 1}.bin", (i * 10_000, 10_000));
            }
            files.Add("cifar-10-batches-bin/test_batch.bin", (50_000, 10_000));
        }
        else
        {
            files.Add("cifar-100-binary/train.bin", (0, 50_000));
            files.Add("cifar-100-binary/test.bin", (50_000, 10_000));
        }
        while (tar.GetNextEntry() is { } entry)
        {
            if (!files.Remove(entry.Name, out var range))
            {
                continue;
            }
            if (entry.DataStream == null || entry.Length != range.Count * (Pixels + (classes == 10 ? 1 : 2)))
            {
                throw new InvalidDataException($"Invalid CIFAR batch: {entry.Name}");
            }
            ReadRecords(entry.DataStream, classes, images.AsSpan(range.Start * Pixels, range.Count * Pixels),
                labels.AsSpan(range.Start, range.Count));
        }
        if (files.Count != 0)
        {
            throw new InvalidDataException($"Missing CIFAR batches: {string.Join(", ", files.Keys)}");
        }
        return (new(images.AsMemory(0, 50_000 * Pixels), labels.AsMemory(0, 50_000)),
            new(images.AsMemory(50_000 * Pixels), labels.AsMemory(50_000)));
    }

    internal static void ReadRecords(Stream stream, int classes, Span<byte> images, Span<int> labels)
    {
        Span<byte> record = stackalloc byte[Pixels + (classes == 10 ? 1 : 2)];
        for (var i = 0; i < labels.Length; ++i)
        {
            stream.ReadExactly(record);
            var label = record[classes == 100 ? 1 : 0];
            if (label >= classes || (classes == 100 && record[0] >= 20))
            {
                throw new InvalidDataException($"Invalid CIFAR-{classes} label at record {i}.");
            }
            labels[i] = label;
            record[^Pixels..].CopyTo(images.Slice(i * Pixels, Pixels));
        }
    }
}
