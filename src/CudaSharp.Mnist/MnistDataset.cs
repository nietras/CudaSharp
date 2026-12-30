using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using CudaSharp.Vision;

namespace CudaSharp.Mnist;

/// <summary>Datasets sharing the MNIST 28x28 image and ten-class label format.</summary>
/// <remarks>See <see href="https://github.com/zalandoresearch/fashion-mnist"/>.</remarks>
public enum MnistKind
{
    Digits, Fashion
}

/// <summary>Downloads and reads the gzip-compressed IDX files for MNIST and Fashion-MNIST.</summary>
/// <remarks>See <see href="https://github.com/zalandoresearch/fashion-mnist#readme"/>.</remarks>
public static class MnistDataset
{
    const string DigitsUrl = "https://storage.googleapis.com/cvdf-datasets/mnist/";
    const string FashionUrl = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/";
    const int ImageSize = 28;
    const int MaxSamples = 60_000;
    public const string TrainImagesFileName = "train-images-idx3-ubyte.gz";
    public const string TrainLabelsFileName = "train-labels-idx1-ubyte.gz";
    public const string TestImagesFileName = "t10k-images-idx3-ubyte.gz";
    public const string TestLabelsFileName = "t10k-labels-idx1-ubyte.gz";

    // Both datasets use identical names and IDX dimensions. Verify the compressed files, including cache hits.
    static readonly (string Name, string DigitsHash, string FashionHash)[] s_files =
    [
        (TrainImagesFileName,
            "440FCABF73CC546FA21475E81EA370265605F56BE210A4024D2CA8F203523609",
            "3AEDE38D61863908AD78613F6A32ED271626DD12800BA2636569512369268A84"),
        (TrainLabelsFileName,
            "3552534A0A558BBED6AED32B30C495CCA23D567EC52CAC8BE1A0730E8010255C",
            "A04F17134AC03560A47E3764E11B92FC97DE4D1BFAF8BA1A3AA29AF54CC90845"),
        (TestImagesFileName,
            "8D422C7B0A1C1C79245A5BCF07FE86E33EEAFEE792B84584AEC276F5A2DBC4E6",
            "346E55B948D973A97E58D2351DDE16A484BD415D4595297633BB08F03DB6A073"),
        (TestLabelsFileName,
            "F7AE60F92E00EC6DEBD23A6088C31DBD2371ECA3FFA0DEFAEFB259924204AEC6",
            "67DA17C76EAFFCA5446C3361AAAB5C3CD6D1C2608764D35DFB1850B086BF8DD5")
    ];

    /// <summary>Ensures both splits of the original handwritten digits dataset are cached.</summary>
    public static Task EnsureDatasetFiles(string localDirectory) =>
        EnsureDatasetFiles(localDirectory, MnistKind.Digits);

    /// <summary>Verifies the cache and downloads missing files for the selected dataset.</summary>
    public static async Task EnsureDatasetFiles(string localDirectory, MnistKind kind, bool includeTest = true)
    {
        var url = kind switch
        {
            MnistKind.Digits => DigitsUrl,
            MnistKind.Fashion => FashionUrl,
            _ => throw new ArgumentOutOfRangeException(nameof(kind))
        };
        Directory.CreateDirectory(localDirectory);
        var missing = new List<(string Name, string Path, string Hash)>();
        foreach (var (name, digitsHash, fashionHash) in s_files)
        {
            if (!includeTest && name is TestImagesFileName or TestLabelsFileName)
            {
                continue;
            }
            var path = Path.Combine(localDirectory, name);
            var hash = kind == MnistKind.Fashion ? fashionHash : digitsHash;
            if (!File.Exists(path))
            {
                missing.Add((name, path, hash));
                continue;
            }
            await DatasetCache.Verify(path, hash);
        }
        await Task.WhenAll(missing.ConvertAll(file => DatasetCache.Download(url + file.Name, file.Path, file.Hash)));
    }

    /// <summary>Downloads a missing file without exposing an incomplete cache entry.</summary>
    public static Task EnsureDatasetFile(string fileUrl, string filePath) =>
        File.Exists(filePath) ? Task.CompletedTask : DatasetCache.Download(fileUrl, filePath, null);

    /// <summary>Reads a split as contiguous grayscale bytes and zero-based class indices.</summary>
    public static ImageBatch ReadSplit(string directory, string imageFile, string labelFile)
    {
        var labels = ReadIdx(Path.Combine(directory, labelFile), images: false);
        var images = ReadIdx(Path.Combine(directory, imageFile), images: true, expectedCount: labels.Length);
        return new(images, Array.ConvertAll(labels, static label => (int)label));
    }

    /// <summary>Reads an IDX image tensor in sample, row, column order.</summary>
    public static Tensor<byte> ParseImagesGz(string filePath)
    {
        var data = ReadIdx(filePath, images: true);
        return Tensor.Create(data, [data.Length / (ImageSize * ImageSize), ImageSize, ImageSize]);
    }

    /// <summary>Reads a one-dimensional IDX tensor of class indices.</summary>
    public static Tensor<byte> ParseLabelsGz(string filePath) => Tensor.Create(ReadIdx(filePath, images: false));

    static byte[] ReadIdx(string path, bool images, int? expectedCount = null)
    {
        using var file = File.OpenRead(path);
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        Span<byte> header = stackalloc byte[images ? 16 : 8];
        gzip.ReadExactly(header);
        var magic = BinaryPrimitives.ReadInt32BigEndian(header);
        var count = BinaryPrimitives.ReadInt32BigEndian(header[4..]);
        if (magic != (images ? 0x0803 : 0x0801))
        {
            throw new InvalidDataException($"Invalid IDX magic 0x{magic:X8} in '{path}'.");
        }
        if (count is <= 0 or > MaxSamples || (expectedCount != null && count != expectedCount))
        {
            throw new InvalidDataException($"Invalid or mismatched IDX sample count {count} in '{path}'.");
        }
        if (images && (BinaryPrimitives.ReadInt32BigEndian(header[8..]) != ImageSize ||
            BinaryPrimitives.ReadInt32BigEndian(header[12..]) != ImageSize))
        {
            throw new InvalidDataException($"Expected 28x28 images in '{path}'.");
        }
        var data = GC.AllocateUninitializedArray<byte>(images ? count * ImageSize * ImageSize : count);
        gzip.ReadExactly(data);
        if (gzip.ReadByte() != -1)
        {
            throw new InvalidDataException($"Unexpected trailing IDX data in '{path}'.");
        }
        if (!images && data.AsSpan().ContainsAnyExceptInRange((byte)0, (byte)9))
        {
            throw new InvalidDataException($"Expected labels from 0 to 9 in '{path}'.");
        }
        return data;
    }

    /// <summary>Packs thresholded image rows into unsigned words for the original benchmark kernels.</summary>
    public static Tensor<uint> PackImages(ReadOnlyTensorSpan<byte> images)
    {
        var count = checked((int)images.Lengths[0]);
        var rows = checked((int)images.Lengths[1]);
        var cols = checked((int)images.Lengths[2]);
        var packedImages = Tensor.CreateFromShapeUninitialized<uint>([count, rows]);
        var imageSamples = images.GetDimensionSpan(0);
        var packedSamples = packedImages.AsTensorSpan().GetDimensionSpan(0);

        for (var i = 0; i < count; i++)
        {
            var imageRows = imageSamples[i].GetDimensionSpan(0);
            var packedRows = packedSamples[i].GetSpan([0], rows);

            for (var r = 0; r < rows; r++)
            {
                var pixels = imageRows[r].GetSpan([0], cols);
                uint rowBits = 0;
                for (var c = 0; c < cols; c++)
                {
                    if (pixels[c] > 127)
                    {
                        rowBits |= (1u << c);
                    }
                }
                packedRows[r] = rowBits;
            }
        }

        return packedImages;
    }

    /// <summary>Repeats leading samples as needed to pad a benchmark tensor.</summary>
    public static Tensor<T> RepeatToCount<T>(Tensor<T> source, int count)
    {
        var sourceCount = checked((int)source.Lengths[0]);
        if (count <= sourceCount)
        {
            return source;
        }

        var sourceLengths = source.Lengths;
        Span<nint> targetLengths = stackalloc nint[sourceLengths.Length];
        targetLengths[0] = count;
        for (var i = 1; i < sourceLengths.Length; i++)
        {
            targetLengths[i] = sourceLengths[i];
        }

        var target = Tensor.CreateFromShapeUninitialized<T>(targetLengths);
        var sourceSpan = MemoryMarshal.CreateSpan(ref source.GetPinnableReference(), checked((int)source.FlattenedLength));
        var targetSpan = MemoryMarshal.CreateSpan(ref target.GetPinnableReference(), checked((int)target.FlattenedLength));
        sourceSpan.CopyTo(targetSpan);

        var sampleSize = checked(sourceSpan.Length / sourceCount);
        for (var i = sourceCount; i < count;)
        {
            var samplesToCopy = Math.Min(sourceCount, count - i);
            var elementsToCopy = checked(samplesToCopy * sampleSize);
            sourceSpan[..elementsToCopy].CopyTo(targetSpan.Slice(checked(i * sampleSize), elementsToCopy));
            i += samplesToCopy;
        }

        return target;
    }
}
