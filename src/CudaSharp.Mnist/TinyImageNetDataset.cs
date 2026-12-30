using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using CudaSharp.Vision;
using OpenCvSharp;

namespace CudaSharp.Mnist;

static class TinyImageNetDataset
{
    const string Url = "https://cs231n.stanford.edu/tiny-imagenet-200.zip";
    const string Hash = "6198C8AE015E2B3E007C7841DA39EC069199B9AA3BFA943A462022FE5E43C821";
    const string Root = "tiny-imagenet-200/";
    const int Size = 64;
    const int Bytes = Size * Size * 3;

    internal static async Task<(ImageBatch Train, ImageBatch Validation)> Load(string directory, bool includeValidation)
    {
        var path = await DatasetCache.Archive(directory, Url, Hash);
        using var archive = ZipFile.OpenRead(path);
        var classes = Lines("wnids.txt").ToArray();
        if (classes.Length != 200 || classes.Distinct(StringComparer.Ordinal).Count() != classes.Length)
        {
            throw new InvalidDataException("Expected 200 distinct Tiny ImageNet classes.");
        }
        var train = Decode(Training(), 100_000);
        var validation = includeValidation ? Decode(Validation(), 10_000) : default;
        return (train, validation);

        ZipArchiveEntry Entry(string name) => archive.GetEntry(Root + name)
            ?? throw new InvalidDataException($"Missing Tiny ImageNet entry: {name}");

        IEnumerable<string> Lines(string name)
        {
            using var reader = new StreamReader(Entry(name).Open());
            while (reader.ReadLine() is { } line)
            {
                yield return line;
            }
        }

        IEnumerable<(ZipArchiveEntry Entry, int Label, int Index)> Training()
        {
            for (var label = 0; label < classes.Length; ++label)
            {
                var id = classes[label];
                for (var i = 0; i < 500; ++i)
                {
                    // Interleave classes so even a contiguous validation tail is representative.
                    yield return (Entry($"train/{id}/images/{id}_{i}.JPEG"), label, i * classes.Length + label);
                }
            }
        }

        IEnumerable<(ZipArchiveEntry Entry, int Label, int Index)> Validation()
        {
            var labels = classes.Index().ToDictionary(p => p.Item, p => p.Index, StringComparer.Ordinal);
            var names = new HashSet<string>(StringComparer.Ordinal);
            foreach (var line in Lines("val/val_annotations.txt"))
            {
                var fields = line.Split('\t');
                if (fields.Length < 2 || !labels.TryGetValue(fields[1], out var label) || !names.Add(fields[0]))
                {
                    throw new InvalidDataException($"Invalid Tiny ImageNet validation annotation: {line}");
                }
                yield return (Entry("val/images/" + fields[0]), label, names.Count - 1);
            }
        }
    }

    static ImageBatch Decode(IEnumerable<(ZipArchiveEntry Entry, int Label, int Index)> entries, int count)
    {
        var images = GC.AllocateUninitializedArray<byte>(checked(count * Bytes));
        var labels = new int[count];
        // ZipArchive shares a seek position. Only the producer reads it; workers decode independent JPEGs.
        Parallel.ForEach(ReadJpegs(), item =>
        {
            DecodeImage(item.Jpeg, item.Name, images.AsSpan(item.Index * Bytes, Bytes));
        });
        return new(images, labels);

        IEnumerable<(byte[] Jpeg, int Index, string Name)> ReadJpegs()
        {
            var seen = 0;
            foreach (var (entry, label, index) in entries)
            {
                if (++seen > count)
                {
                    throw new InvalidDataException("Too many Tiny ImageNet images.");
                }
                var jpeg = GC.AllocateUninitializedArray<byte>(checked((int)entry.Length));
                using (var source = entry.Open())
                {
                    source.ReadExactly(jpeg);
                }
                labels[index] = label;
                yield return (jpeg, index, entry.FullName);
            }
            if (seen != count)
            {
                throw new InvalidDataException($"Expected {count} Tiny ImageNet images, found {seen}.");
            }
        }
    }

    internal static void DecodeImage(ReadOnlySpan<byte> jpeg, string name, Span<byte> destination)
    {
        using var image = Cv2.ImDecode(jpeg, ImreadModes.Color);
        if (image.Empty() || image.Rows != Size || image.Cols != Size ||
            image.Type() != MatType.CV_8UC3 || !image.IsContinuous())
        {
            throw new InvalidDataException($"Expected a 64x64 BGR image in '{name}'.");
        }
        MemoryMarshal.AsBytes(image.AsSpan<Vec3b>()).CopyTo(destination);
    }
}
