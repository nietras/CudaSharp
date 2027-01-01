using System;
using System.Buffers;
using System.Collections.Generic;
using System.Formats.Tar;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;
using OpenCvSharp;

namespace CudaSharp.Mnist;

sealed partial class ImageNetDataset
{
    const string TrainArchive = "ILSVRC2012_img_train.tar";
    const string ValidationArchive = "ILSVRC2012_img_val.tar";

    // TFDS lists synsets in order of validation image number, not archive order.
    const string ValidationLabelsUrl = "https://raw.githubusercontent.com/tensorflow/datasets/" +
        "252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/datasets/imagenet2012/validation_labels.txt";
    const string ValidationLabelsHash = "313FC3F23C864DDE9183C9A368809065765DD1B657A6904FDED44E3E46D34604";

    static async Task<(ImageNetDataset Train, ImageNetDataset Validation)> OpenArchivesAsync(
        string directory, int validationSize, DatasetKind kind)
    {
        var trainPath = Path.Combine(directory, TrainArchive);
        var validationPath = Path.Combine(directory, ValidationArchive);
        if (!File.Exists(trainPath))
        {
            throw new FileNotFoundException(
                $"Expected train class folders, Hugging Face Parquet shards or {TrainArchive} in '{directory}'.", trainPath);
        }
        if (validationSize == 0 && !File.Exists(validationPath))
        {
            throw new FileNotFoundException($"Supply {ValidationArchive} or specify --validation-size.", validationPath);
        }
        var (samples, classes) = IndexTraining(trainPath, kind);
        if (validationSize > 0)
        {
            return Holdout(samples, classes.Length, validationSize, trainPath);
        }
        var labels = await DatasetCache.Archive(directory, ValidationLabelsUrl, ValidationLabelsHash);
        var synsets = await File.ReadAllLinesAsync(labels);
        var validation = IndexValidation(validationPath, classes, synsets);
        return (new(samples, classes.Length, trainPath), validation);
    }

    static (Sample[] Samples, string[] Classes) IndexTraining(string path, DatasetKind kind)
    {
        using var stream = File.OpenRead(path);
        using var archive = new TarReader(stream);
        var groups = new SortedDictionary<string, TarEntry>(StringComparer.Ordinal);
        while (archive.GetNextEntry() is { } entry)
        {
            if (entry.EntryType == TarEntryType.Directory)
            {
                continue;
            }
            var name = Path.GetFileName(entry.Name);
            if (!name.EndsWith(".tar", StringComparison.Ordinal) || name.Length == 4 ||
                entry.DataStream is not { CanSeek: true } || entry.Length > stream.Length - entry.DataOffset ||
                !groups.TryAdd(name[..^4], entry))
            {
                throw new InvalidDataException($"Invalid or duplicate ImageNet class archive '{entry.Name}'.");
            }
        }
        var classes = kind == DatasetKind.ImageNet100 && groups.Count > 100
            ? groups.Keys.Where(ImageNet100Classes.Contains).ToArray()
            : groups.Keys.ToArray();
        CheckClassCount(kind, classes.Length, path);
        var samples = new List<Sample>(checked(classes.Length * 1300));
        var images = new SortedDictionary<string, Sample>(StringComparer.Ordinal);
        for (var label = 0; label < classes.Length; ++label)
        {
            var group = groups[classes[label]];
            using var inner = new TarReader(group.DataStream!, leaveOpen: true);
            images.Clear();
            while (inner.GetNextEntry() is { } image)
            {
                if (image.EntryType == TarEntryType.Directory)
                {
                    continue;
                }
                var name = Path.GetFileName(image.Name);
                var sample = ImageEntry(image, label, group.DataOffset, group.Length);
                if (!name.EndsWith(".JPEG", StringComparison.OrdinalIgnoreCase) || !images.TryAdd(name, sample))
                {
                    throw new InvalidDataException($"Invalid or duplicate training image '{image.Name}'.");
                }
            }
            if (images.Count == 0)
            {
                throw new InvalidDataException($"Empty ImageNet class archive '{group.Name}'.");
            }
            samples.AddRange(images.Values);
        }
        return (samples.ToArray(), classes);
    }

    internal static ImageNetDataset IndexValidation(string path, string[] classes, string[] synsets)
    {
        var labels = classes.Index().ToDictionary(pair => pair.Item, pair => pair.Index, StringComparer.Ordinal);
        var seen = new bool[synsets.Length];
        var counts = new int[classes.Length];
        var samples = new List<Sample>();
        using var stream = File.OpenRead(path);
        using var archive = new TarReader(stream);
        while (archive.GetNextEntry() is { } entry)
        {
            if (entry.EntryType == TarEntryType.Directory)
            {
                continue;
            }
            const string prefix = "ILSVRC2012_val_";
            const string suffix = ".JPEG";
            var name = Path.GetFileName(entry.Name).AsSpan();
            if (name.Length != prefix.Length + 8 + suffix.Length || !name.StartsWith(prefix, StringComparison.Ordinal) ||
                !name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase) ||
                !int.TryParse(name.Slice(prefix.Length, 8), NumberStyles.None, CultureInfo.InvariantCulture, out var id) ||
                id < 1 || id > seen.Length || seen[id - 1])
            {
                throw new InvalidDataException($"Invalid or duplicate validation image '{entry.Name}'.");
            }
            seen[id - 1] = true;
            if (labels.TryGetValue(synsets[id - 1], out var label))
            {
                counts[label]++;
                samples.Add(ImageEntry(entry, label, 0, stream.Length));
            }
        }
        if (seen.Contains(false) || counts.Contains(0))
        {
            throw new InvalidDataException("Incomplete ImageNet validation archive or mismatched training synsets.");
        }
        return new(samples.ToArray(), classes.Length, path);
    }

    static Sample ImageEntry(TarEntry entry, int label, long start, long length)
    {
        if (entry.EntryType is not (TarEntryType.RegularFile or TarEntryType.V7RegularFile) ||
            entry.DataOffset < 0 || entry.Length is <= 0 or > 64 * 1024 * 1024 || entry.Length > length - entry.DataOffset)
        {
            throw new InvalidDataException($"Invalid ImageNet image payload '{entry.Name}'.");
        }
        return new(null, label, (int)entry.Length, checked(start + entry.DataOffset));
    }

    static Mat ReadImage(SafeFileHandle file, Sample sample)
    {
        var buffer = ArrayPool<byte>.Shared.Rent(sample.Length);
        try
        {
            var jpeg = buffer.AsSpan(0, sample.Length);
            ReadExactly(file, jpeg, sample.Offset);
            return Cv2.ImDecode(jpeg, ImreadModes.Color);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    static void ReadExactly(SafeFileHandle file, Span<byte> buffer, long offset)
    {
        var position = 0;
        while (position < buffer.Length)
        {
            var read = RandomAccess.Read(file, buffer[position..], offset + position);
            if (read == 0)
            {
                throw new EndOfStreamException($"Truncated ImageNet image at offset {offset}.");
            }
            position += read;
        }
    }
}
