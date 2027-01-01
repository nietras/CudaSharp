using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CudaSharp.Vision;
using OpenCvSharp;

namespace CudaSharp.Mnist;

// Index sample locations once. Each worker writes directly into its assigned region of the batch.
sealed partial class ImageNetDataset
{
    // CMC ImageNet-100 membership, sorted to match the folder loader's ordinal labels.
    // https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt
    const string CmcSynsets = """
        n01558993 n01692333 n01729322 n01735189 n01749939 n01773797 n01820546 n01855672 n01978455 n01980166
        n01983481 n02009229 n02018207 n02085620 n02086240 n02086910 n02087046 n02089867 n02089973 n02090622
        n02091831 n02093428 n02099849 n02100583 n02104029 n02105505 n02106550 n02107142 n02108089 n02109047
        n02113799 n02113978 n02114855 n02116738 n02119022 n02123045 n02138441 n02172182 n02231487 n02259212
        n02326432 n02396427 n02483362 n02488291 n02701002 n02788148 n02804414 n02859443 n02869837 n02877765
        n02974003 n03017168 n03032252 n03062245 n03085013 n03259280 n03379051 n03424325 n03492542 n03494278
        n03530642 n03584829 n03594734 n03637318 n03642806 n03764736 n03775546 n03777754 n03785016 n03787032
        n03794056 n03837869 n03891251 n03903868 n03930630 n03947888 n04026417 n04067472 n04099969 n04111531
        n04127249 n04136333 n04229816 n04238763 n04336792 n04418357 n04429376 n04435653 n04485082 n04493381
        n04517823 n04589890 n04592741 n07714571 n07715103 n07753275 n07831146 n07836838 n13037406 n13040303
        """;

    internal static readonly IReadOnlySet<string> ImageNet100Classes =
        CmcSynsets.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);

    readonly record struct Sample(string? Path, int Label, int Length = 0, long Offset = 0,
        ParquetGroup? Group = null, int Row = 0)
    {
    }

    readonly ArraySegment<Sample> _samples;
    readonly string? _archive;

    ImageNetDataset(ArraySegment<Sample> samples, int classes, string? archive = null)
    {
        _samples = samples;
        _archive = archive;
        Classes = classes;
    }

    internal int Count => _samples.Count;
    internal int Classes { get; }

    internal static Task<(ImageNetDataset Train, ImageNetDataset Validation)> OpenAsync(
        string directory, int validationSize, DatasetKind kind, string? bitmapCache = null, int bitmapSize = 256)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(validationSize);
        if (bitmapCache == null && Directory.Exists(Path.Combine(directory, "train")))
        {
            return Task.FromResult(Load(directory, validationSize, kind));
        }
        foreach (var root in new[] { directory, Path.Combine(directory, "data") })
        {
            if (Directory.Exists(root) && Directory.EnumerateFiles(root, "train-*.parquet").Any())
            {
                return OpenParquetAsync(root, validationSize, kind, bitmapCache, bitmapSize);
            }
        }
        if (bitmapCache != null)
        {
            throw new FileNotFoundException($"--bitmap-cache requires ImageNet Parquet shards in '{directory}' or its data subfolder.");
        }
        return OpenArchivesAsync(directory, validationSize, kind);
    }

    internal static (ImageNetDataset Train, ImageNetDataset Validation) Load(string directory, int validationSize,
        DatasetKind kind = DatasetKind.ImageNet)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(validationSize);
        var train = Directories("train");
        var validation = validationSize == 0 ? Directories("val") : null;
        if (validation != null && !train.Select(d => d.Name).SequenceEqual(validation.Select(d => d.Name), StringComparer.Ordinal))
        {
            throw new InvalidDataException("ImageNet val must contain the same class directories as train.");
        }
        var samples = Index(train);
        if (validation == null)
        {
            return Holdout(samples, train.Length, validationSize);
        }
        return (new(samples, train.Length), new(Index(validation), train.Length));

        DirectoryInfo[] Directories(string split)
        {
            var folders = new DirectoryInfo(Path.Combine(directory, split)).GetDirectories();
            if (kind == DatasetKind.ImageNet100 && folders.Length > 100)
            {
                // Select before enumerating files: no image copies or index of unused classes.
                folders = Array.FindAll(folders, d => ImageNet100Classes.Contains(d.Name));
            }
            CheckClassCount(kind, folders.Length, split);
            Array.Sort(folders, static (a, b) => string.CompareOrdinal(a.Name, b.Name));
            return folders;
        }
    }

    static void CheckClassCount(DatasetKind kind, int count, string split)
    {
        if (kind == DatasetKind.ImageNet100 && count != 100)
        {
            throw new InvalidDataException($"Expected 100 prepared classes or all 100 CMC synsets under {split}.");
        }
        if (kind == DatasetKind.ImageNet1000 && count != 1000)
        {
            throw new InvalidDataException($"Expected 1,000 ImageNet classes under {split}, found {count}.");
        }
        if (count < 2)
        {
            throw new InvalidDataException($"Expected at least two ImageNet classes under {split}.");
        }
    }

    static (ImageNetDataset Train, ImageNetDataset Validation) Holdout(Sample[] samples, int classes,
        int validationSize, string? archive = null)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(validationSize, samples.Length);
        // The index is class-major. Use a fixed split independent of the model/shuffle seed.
        new Random(42).Shuffle(samples);
        var split = samples.Length - validationSize;
        return (new(new(samples, 0, split), classes, archive), new(new(samples, split, validationSize), classes, archive));
    }

    static Sample[] Index(DirectoryInfo[] classes)
    {
        var samples = new List<Sample>();
        for (var label = 0; label < classes.Length; ++label)
        {
            var directory = classes[label].FullName;
            var start = samples.Count;
            foreach (var path in Directory.EnumerateFiles(directory).Order(StringComparer.Ordinal))
            {
                var extension = Path.GetExtension(path.AsSpan());
                if (extension.Equals(".jpeg", StringComparison.OrdinalIgnoreCase) ||
                    extension.Equals(".jpg", StringComparison.OrdinalIgnoreCase) ||
                    extension.Equals(".png", StringComparison.OrdinalIgnoreCase))
                {
                    samples.Add(new(path, label));
                }
            }
            if (samples.Count == start)
            {
                throw new InvalidDataException($"No JPEG or PNG images in '{directory}'.");
            }
        }
        return samples.ToArray();
    }

    internal ImageDataset AsDataset(int size, ImageFormat format = ImageFormat.Bgr24)
    {
        return _samples[0].Group == null
            ? new(Count, format, 3, size, size, Read)
            : new(Count, format, 3, size, size, GroupSizes(_samples),
                order => _samples[0].Group!.Bitmaps == null
                    ? new ParquetImages(this, size, order)
                    : new BitmapImages(this, size, order));

        void Read(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, Random? random) =>
            ReadBatch(indices, images, labels, size, random);
    }

    unsafe void ReadBatch(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, int size,
        Random? random, ReadOnlyMemory<byte>[]? encoded = null, BitmapImages? bitmaps = null)
    {
        var bytes = checked(size * size * 3);
        int[]? seeds = null;
        if (random != null)
        {
            seeds = new int[indices.Length];
            for (var i = 0; i < seeds.Length; ++i)
            {
                seeds[i] = random.Next();
            }
        }
        for (var i = 0; i < indices.Length; ++i)
        {
            labels[i] = _samples[indices.Span[i]].Label;
        }
        using var file = _archive == null ? null : File.OpenHandle(_archive, options: FileOptions.RandomAccess);
        fixed (byte* pixels = images)
        {
            // Parallel.For joins before the pin is released. No worker shares an RNG or output pixels.
            var address = (IntPtr)pixels;
            Parallel.For(0, indices.Length, i =>
            {
                var sample = _samples[indices.Span[i]];
                var crop = seeds == null ? null : new Random(seeds[i]);
                var destination = new Span<byte>((byte*)address + i * bytes, bytes);
                if (bitmaps != null)
                {
                    bitmaps.Read(sample, destination, crop);
                    return;
                }
                using var image = encoded != null ? Cv2.ImDecode(encoded[i].Span, ImreadModes.Color) :
                    file != null ? ReadImage(file, sample) : Cv2.ImRead(sample.Path!, ImreadModes.Color);
                if (image.Empty() || image.Type() != MatType.CV_8UC3)
                {
                    var source = sample.Group is { } group ? $"{group} row {sample.Row}" :
                        sample.Path ?? $"{_archive} at offset {sample.Offset}";
                    throw new InvalidDataException($"Cannot decode '{source}' as an 8-bit BGR image.");
                }
                Resize(image, destination, size, crop);
            });
        }
    }

    static unsafe void Resize(Mat image, Span<byte> destination, int size, Random? random)
    {
        using var crop = image.SubMat(Crop(image.Cols, image.Rows, random));
        fixed (byte* pixels = destination)
        {
            using var output = Mat.WrapPixelData(size, size, MatType.CV_8UC3, (IntPtr)pixels);
            Cv2.Resize(crop, output, new Size(size, size));
            if (random?.Next(2) == 1)
            {
                Cv2.Flip(output, output, FlipMode.Y);
            }
        }
    }

    static Rect Crop(int width, int height, Random? random)
    {
        if (random != null)
        {
            for (var i = 0; i < 10; ++i)
            {
                var area = (0.08 + 0.92 * random.NextDouble()) * width * height;
                var ratio = Math.Pow(4.0 / 3, 2 * random.NextDouble() - 1);
                var w = (int)Math.Round(Math.Sqrt(area * ratio));
                var h = (int)Math.Round(Math.Sqrt(area / ratio));
                if (w > 0 && w <= width && h > 0 && h <= height)
                {
                    return new(random.Next(width - w + 1), random.Next(height - h + 1), w, h);
                }
            }
        }
        var side = Math.Max(1, (int)Math.Round(Math.Min(width, height) * 0.875));
        return new((width - side) / 2, (height - side) / 2, side, side);
    }
}
