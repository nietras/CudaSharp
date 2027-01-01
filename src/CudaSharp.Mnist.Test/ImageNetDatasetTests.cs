using System;
using System.Formats.Tar;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using OpenCvSharp;
using Parquet;
using Parquet.Schema;

namespace CudaSharp.Mnist.Test;

/// <summary>Verifies image decoding from folders, archives and Parquet shards on small local fixtures.</summary>
[TestClass]
public sealed class ImageNetDatasetTests : IDisposable
{
    readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();

    /// <summary>Reads Hub-style nested images across row groups and shards, with out-of-order and repeated indices.</summary>
    [TestMethod]
    public async Task StreamsParquetShardsAndHoldout()
    {
        var root = _directory.CreateSubdirectory("data").FullName;
        await WriteParquet(Path.Combine(root, "train-00001-of-00002.parquet"), 90);
        await Assert.ThrowsExactlyAsync<InvalidDataException>(() => ImageNetDataset.OpenAsync(root, 1, DatasetKind.ImageNet));
        await WriteParquet(Path.Combine(root, "train-00000-of-00002.parquet"), 30);
        var split = await ImageNetDataset.OpenAsync(root, 3, DatasetKind.ImageNet);
        Assert.AreEqual(5, split.Train.Count);
        Assert.AreEqual(3, split.Validation.Count);
        await WriteParquet(Path.Combine(root, "validation-00000-of-00001.parquet"), 150);
        var (train, validation) = await ImageNetDataset.OpenAsync(_directory.FullName, 0, DatasetKind.ImageNet);
        Assert.AreEqual(2, train.Classes);
        Assert.AreEqual(8, train.Count);
        Assert.AreEqual(4, validation.Count);
        Check(train, [3, 0, 4, 7, 7], [1, 0, 0, 1, 1], [60, 30, 90, 120, 120]);
        Check(validation, [1, 2], [1, 0], [160, 170]);

        static void Check(ImageNetDataset split, int[] order, int[] expected, int[] blue)
        {
            var data = split.AsDataset(8);
            var labels = new int[order.Length];
            var pixels = new byte[order.Length * data.ImageBytes];
            data.ReadBatch(order, pixels, labels);
            CollectionAssert.AreEqual(expected, labels);
            for (var i = 0; i < order.Length; ++i)
            {
                Assert.AreEqual(blue[i], pixels[i * data.ImageBytes], 3);
            }
        }
    }

    /// <summary>Cached pixels match pre-resized BGR images with and without seeded per-draw transforms.</summary>
    [TestMethod]
    public async Task DownsamplesOnceAndPreservesSeededCrops()
    {
        var root = _directory.FullName;
        var cache = Path.Combine(root, "bitmaps");
        var reference = _directory.CreateSubdirectory("reference").FullName;
        using var image = new Mat(24, 36, MatType.CV_8UC3, new Scalar(12, 34, 56));
        using var stripe = image.SubMat(new Rect(4, 3, 12, 16));
        stripe.SetTo(new Scalar(47, 133, 200));
        using var resized = new Mat();
        Cv2.Resize(image, resized, new Size(12, 8), 0, 0, InterpolationFlags.Area);
        foreach (var split in new[] { "train", "validation" })
        {
            var file = $"{split}-00000-of-00001.parquet";
            await WriteParquet(Path.Combine(root, file),
                ([image.ImEncode(".png")], ["a"], [0]), ([Image(123)], ["b"], [1]));
            await WriteParquet(Path.Combine(reference, file),
                ([resized.ImEncode(".png")], ["a"], [0]), ([Image(123)], ["b"], [1]));
        }
        var expected = await ImageNetDataset.OpenAsync(reference, 0, DatasetKind.ImageNet);
        var actual = await ImageNetDataset.OpenAsync(root, 0, DatasetKind.ImageNet, cache, 8);
        int[] order = [0, 0, 0, 0];
        var pixels = new byte[order.Length * 7 * 7 * 3];
        var baseline = new byte[pixels.Length];
        var labels = new int[order.Length];
        expected.Train.AsDataset(7).ReadBatch(order, baseline, labels, new Random(73));
        actual.Train.AsDataset(7).ReadBatch(order, pixels, labels, new Random(73));
        CollectionAssert.AreEqual(baseline, pixels);
        actual.Train.AsDataset(7).ReadBatch(order, pixels, labels, new Random(74));
        CollectionAssert.AreNotEqual(baseline, pixels);
        expected.Validation.AsDataset(7).ReadBatch(order, baseline, labels);
        actual.Validation.AsDataset(7).ReadBatch(order, pixels, labels);
        CollectionAssert.AreEqual(baseline, pixels);
        var shard = Directory.GetFiles(cache, "train-*.bgr24", SearchOption.AllDirectories).Single();
        var timestamp = File.GetLastWriteTimeUtc(shard);
        var reopened = await ImageNetDataset.OpenAsync(root, 0, DatasetKind.ImageNet, cache, 8);
        Assert.AreEqual(timestamp, File.GetLastWriteTimeUtc(shard));
        reopened.Train.AsDataset(7).ReadBatch(new[] { 1, 0, 1, 1 }, pixels, labels);
        CollectionAssert.AreEqual(new[] { 1, 0, 1, 1 }, labels);
        Assert.AreEqual(123, pixels[0], 3);
        using (var output = File.OpenWrite(shard))
        {
            output.SetLength(output.Length - 1);
        }
        await Assert.ThrowsExactlyAsync<InvalidDataException>(() =>
            ImageNetDataset.OpenAsync(root, 0, DatasetKind.ImageNet, cache, 8));
    }

    /// <summary>Holdouts reuse the original shard coordinates, but a changed source invalidates the cache.</summary>
    [TestMethod]
    public async Task CachedHoldoutKeepsSourceRowsAndRejectsStaleShards()
    {
        var root = _directory.FullName;
        var cache = Path.Combine(root, "cache");
        var source = Path.Combine(root, "train-00000-of-00001.parquet");
        await WriteParquet(source, 30);
        var streamed = await ImageNetDataset.OpenAsync(root, 2, DatasetKind.ImageNet);
        var cached = await ImageNetDataset.OpenAsync(root, 2, DatasetKind.ImageNet, cache);
        var expected = new byte[2 * 8 * 8 * 3];
        var actual = new byte[expected.Length];
        var labels = new int[2];
        foreach (var (left, right) in new[] { (streamed.Train, cached.Train), (streamed.Validation, cached.Validation) })
        {
            left.AsDataset(8).ReadBatch(new[] { 1, 0 }, expected, labels);
            right.AsDataset(8).ReadBatch(new[] { 1, 0 }, actual, labels);
            CollectionAssert.AreEqual(expected, actual);
        }
        File.SetLastWriteTimeUtc(source, File.GetLastWriteTimeUtc(source).AddMinutes(-1));
        await Assert.ThrowsExactlyAsync<InvalidDataException>(() =>
            ImageNetDataset.OpenAsync(root, 2, DatasetKind.ImageNet, cache));
    }

    /// <summary>The CMC split uses identical dense synset labels even when source IDs and row order differ.</summary>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task FiltersParquetBySynsetInBothSplits(bool cached)
    {
        var root = _directory.FullName;
        var names = ImageNetDataset.ImageNet100Classes.Order(StringComparer.Ordinal).ToArray();
        foreach (var split in new[] { "train", "validation" })
        {
            var synsets = split == "train" ? names.Reverse() : names;
            var paths = synsets.Prepend("n01440764").Select(s => $"{split}_001_{s}.JPEG").ToArray();
            var payloads = paths.Select((_, i) => Image(i + 20)).ToArray();
            var labels = Enumerable.Range(0, paths.Length).Select(i => (long?)i).ToArray();
            await WriteParquet(Path.Combine(root, $"{split}-00000-of-00001.parquet"), (payloads, paths, labels));
        }
        var cache = cached ? Path.Combine(root, "cache") : null;
        if (cached)
        {
            await ImageNetDataset.OpenAsync(root, 0, DatasetKind.ImageNet, cache);
        }
        var (train, validation) = await ImageNetDataset.OpenAsync(root, 0, DatasetKind.ImageNet100, cache);
        Assert.AreEqual(100, train.Count);
        Assert.AreEqual(100, validation.Count);
        var pixels = new byte[2 * 8 * 8 * 3];
        var targets = new int[2];
        train.AsDataset(8).ReadBatch(new[] { 0, 99 }, pixels, targets);
        CollectionAssert.AreEqual(new[] { 99, 0 }, targets);
        Assert.AreEqual(21, pixels[0], 3);
        Assert.AreEqual(120, pixels[^3], 3);
        validation.AsDataset(8).ReadBatch(new[] { 0, 99 }, pixels, targets);
        CollectionAssert.AreEqual(new[] { 0, 99 }, targets);
    }

    /// <summary>A null label must not shift subsequent images onto the wrong targets.</summary>
    [TestMethod]
    public async Task RejectsMissingParquetLabel()
    {
        var root = _directory.FullName;
        await WriteParquet(Path.Combine(root, "train-00000-of-00001.parquet"),
            ([Image(30), Image(50), Image(70)], ["a", "b", "c"], [0, null, 1]));
        await Assert.ThrowsExactlyAsync<InvalidDataException>(() => ImageNetDataset.OpenAsync(root, 1, DatasetKind.ImageNet));
    }

    static Task WriteParquet(string file, int blue) => WriteParquet(file,
        ([Image(blue), Image(blue + 10)], ["a", "b"], [0, 1]),
        ([Image(blue + 20), Image(blue + 30)], ["c", "d"], [0, 1]));

    static async Task WriteParquet(string file, params (byte[][] Images, string[] Paths, long?[] Labels)[] groups)
    {
        var bytes = new DataField<ReadOnlyMemory<byte>>("bytes", true);
        var path = new DataField<ReadOnlyMemory<char>>("path", true);
        var label = new DataField<long>("label", true);
        var schema = new ParquetSchema(new StructField("image", bytes, path), label);
        await using var stream = File.Create(file);
        await using var writer = await ParquetWriter.CreateAsync(schema, stream);
        foreach (var group in groups)
        {
            using var rows = writer.CreateRowGroup();
            await rows.WriteAsync(bytes, group.Images);
            await rows.WriteAsync(path, group.Paths);
            await rows.WriteAsync<long>(label, group.Labels);
        }
    }

    /// <summary>Checks interleaved BGR pixels, including the last pixel, and rejects the wrong dimensions.</summary>
    [TestMethod]
    public void TinyImageNetDecodesBgr()
    {
        using var source = new Mat(64, 64, MatType.CV_8UC3, new Scalar(15, 77, 210));
        var bytes = new byte[64 * 64 * 3];
        TinyImageNetDataset.DecodeImage(source.ImEncode(".jpg"), "color.JPEG", bytes);
        for (var i = 0; i < bytes.Length; i += 3)
        {
            Assert.AreEqual(15, bytes[i], 2);
            Assert.AreEqual(77, bytes[i + 1], 2);
            Assert.AreEqual(210, bytes[i + 2], 2);
        }
        using var cropped = source.SubMat(new Rect(0, 0, 63, 64));
        var invalid = cropped.ImEncode(".jpg");
        Assert.ThrowsExactly<InvalidDataException>(() => TinyImageNetDataset.DecodeImage(invalid, "bad.JPEG", bytes));
    }

    /// <summary>Checks sorted label mapping, shuffled batches, exact tails and centered validation crops.</summary>
    [TestMethod]
    public void StreamsShuffledImagesAndValidation()
    {
        Write("train", "z", "1.png", 19);
        Write("train", "a", "2.png", 29);
        Write("train", "a", "1.png", 39);
        Write("val", "z", "1.png", 49);
        Write("val", "a", "1.png", 59);
        var (train, validation) = ImageNetDataset.Load(_directory.FullName, 0);
        var data = train.AsDataset(8);
        var pixels = new byte[2 * data.ImageBytes];
        var labels = new int[2];
        var random = new Random(7);
        data.ReadBatch(new[] { 2, 0 }, pixels, labels, random);
        CollectionAssert.AreEqual(new[] { 1, 0 }, labels);
        Assert.AreEqual((byte)19, pixels[0]);
        Assert.AreEqual((byte)39, pixels[data.ImageBytes]);
        data.ReadBatch(new[] { 1 }, pixels.AsSpan(0, data.ImageBytes), labels.AsSpan(0, 1), random);
        Assert.AreEqual((byte)29, pixels[0]);
        Assert.AreEqual((byte)39, pixels[data.ImageBytes]);
        var evaluation = validation.AsDataset(7);
        var centers = new byte[2 * evaluation.ImageBytes];
        evaluation.ReadBatch(new[] { 0, 1 }, centers, labels);
        CollectionAssert.AreEqual(new[] { 0, 1 }, labels);
        Assert.AreEqual((byte)59, centers[0]);
        Assert.AreEqual((byte)49, centers[^3]);
        Assert.AreEqual((byte)177, centers[2]);
        Assert.AreEqual((byte)177, centers[^1]);
    }

    /// <summary>Parallel crop and flip decisions follow sample order, not batch boundaries or worker scheduling.</summary>
    [TestMethod]
    public void SeededCropsMatchAcrossParallelAndSingleImageReads()
    {
        Write("train", "a", "1.png", 19);
        Write("train", "b", "1.png", 29);
        var (train, _) = ImageNetDataset.Load(_directory.FullName, 1);
        var data = train.AsDataset(8);
        var indices = new int[16];
        var labels = new int[indices.Length];
        var parallel = new byte[indices.Length * data.ImageBytes];
        var serial = new byte[parallel.Length];
        data.ReadBatch(indices, parallel, labels, new Random(73));
        var random = new Random(73);
        for (var i = 0; i < indices.Length; ++i)
        {
            data.ReadBatch(indices.AsMemory(i, 1), serial.AsSpan(i * data.ImageBytes, data.ImageBytes),
                labels.AsSpan(i, 1), random);
        }
        CollectionAssert.AreEqual(parallel, serial);
        data.ReadBatch(indices, parallel, labels, new Random(74));
        CollectionAssert.AreNotEqual(parallel, serial);
    }

    /// <summary>Only the CMC synsets are indexed, with identical dense labels in both splits.</summary>
    [TestMethod]
    public void FiltersImageNet100BeforeIndexing()
    {
        foreach (var split in new[] { "train", "val" })
        {
            _directory.CreateSubdirectory(Path.Combine(split, "n00000000"));
            foreach (var name in ImageNetDataset.ImageNet100Classes)
            {
                Write(split, name, "image.png", name == "n01558993" ? 17 : 99);
            }
        }
        var (train, validation) = ImageNetDataset.Load(_directory.FullName, 0, DatasetKind.ImageNet100);
        foreach (var data in new[] { train, validation })
        {
            Assert.AreEqual(100, data.Classes);
            Assert.AreEqual(100, data.Count);
            var pixels = new byte[2 * 8 * 8 * 3];
            var labels = new int[2];
            data.AsDataset(8).ReadBatch(new[] { 99, 0 }, pixels, labels);
            CollectionAssert.AreEqual(new[] { 99, 0 }, labels);
            Assert.AreEqual((byte)99, pixels[0]);
            Assert.AreEqual((byte)17, pixels[^3]);
        }
        Assert.ThrowsExactly<InvalidDataException>(() =>
            ImageNetDataset.Load(_directory.FullName, 0, DatasetKind.ImageNet1000));
    }

    /// <summary>Rejects a different validation vocabulary, but allows a split from training alone.</summary>
    [TestMethod]
    public void RejectsUnmatchedValidationClasses()
    {
        Write("train", "a", "1.png", 19);
        Write("train", "b", "1.png", 29);
        Write("val", "b", "1.png", 39);
        Write("val", "c", "1.png", 49);
        Assert.ThrowsExactly<InvalidDataException>(() => ImageNetDataset.Load(_directory.FullName, 0));
        var (train, validation) = ImageNetDataset.Load(_directory.FullName, 1);
        var labels = new int[2];
        var pixels = new byte[8 * 8 * 3];
        train.AsDataset(8).ReadBatch(new[] { 0 }, pixels, labels.AsSpan(0, 1));
        validation.AsDataset(8).ReadBatch(new[] { 0 }, pixels, labels.AsSpan(1));
        Assert.AreNotEqual(labels[0], labels[1]);
    }

    /// <summary>Nested archives and extracted folders must yield the same holdout, augmentations and labels.</summary>
    [TestMethod]
    public async Task TrainsDirectlyFromNestedClassArchives()
    {
        var root = _directory.FullName;
        using (var archive = new TarWriter(File.Create(Path.Combine(root, "ILSVRC2012_img_train.tar"))))
        {
            foreach (var name in new[] { "n00000002", "n00000001" })
            {
                using var group = new MemoryStream();
                using (var inner = new TarWriter(group, leaveOpen: true))
                {
                    for (var i = 4; i > 0; --i)
                    {
                        var jpeg = Image((name[^1] - '0') * 50 + i * 5);
                        Add(inner, $"{name}_{i}.JPEG", jpeg);
                    }
                }
                Add(archive, name + ".tar", group.ToArray());
            }
        }
        var indexed = await ImageNetDataset.OpenAsync(root, 2, DatasetKind.ImageNet);
        Assert.AreEqual(6, indexed.Train.Count);
        Assert.AreEqual(2, indexed.Validation.Count);
        foreach (var name in new[] { "n00000001", "n00000002" })
        {
            var folder = _directory.CreateSubdirectory(Path.Combine("train", name));
            for (var i = 1; i <= 4; ++i)
            {
                File.WriteAllBytes(Path.Combine(folder.FullName, $"{name}_{i}.JPEG"), Image((name[^1] - '0') * 50 + i * 5));
            }
        }
        var folders = await ImageNetDataset.OpenAsync(root, 2, DatasetKind.ImageNet);
        Compare(indexed.Train, folders.Train, [5, 3, 0, 1, 2, 4, 5], true);
        Compare(indexed.Validation, folders.Validation, [0, 1], false);

        static void Compare(ImageNetDataset indexed, ImageNetDataset folders, int[] order, bool augment)
        {
            var pixels = new byte[order.Length * 8 * 8 * 3];
            var labels = new int[order.Length];
            var expected = new byte[pixels.Length];
            var targets = new int[order.Length];
            folders.AsDataset(8).ReadBatch(order, expected, targets, augment ? new Random(17) : null);
            indexed.AsDataset(8).ReadBatch(order, pixels, labels, augment ? new Random(17) : null);
            CollectionAssert.AreEqual(targets, labels);
            CollectionAssert.AreEqual(expected, pixels);
        }
    }

    /// <summary>Validation synsets are keyed by the file number, not by tar order or subset position.</summary>
    [TestMethod]
    public void MapsOutOfOrderArchiveValidationLabels()
    {
        var path = Path.Combine(_directory.FullName, "ILSVRC2012_img_val.tar");
        using (var tar = new TarWriter(File.Create(path)))
        {
            Add(tar, "ILSVRC2012_val_00000003.JPEG", Image(73));
            Add(tar, "ILSVRC2012_val_00000001.JPEG", Image(21));
            Add(tar, "ILSVRC2012_val_00000002.JPEG", Image(41));
        }
        var data = ImageNetDataset.IndexValidation(path, ["a", "c"], ["a", "b", "c"]).AsDataset(8);
        Assert.AreEqual(2, data.Count);
        var labels = new int[2];
        var pixels = new byte[2 * data.ImageBytes];
        data.ReadBatch(new[] { 1, 0 }, pixels, labels);
        CollectionAssert.AreEqual(new[] { 0, 1 }, labels);
        Assert.AreEqual(21, pixels[0], 3);
        Assert.AreEqual(73, pixels[data.ImageBytes], 3);
        Assert.ThrowsExactly<InvalidDataException>(() =>
            ImageNetDataset.IndexValidation(path, ["a", "c"], ["a", "b", "c", "c"]));
    }

    static byte[] Image(int blue)
    {
        using var image = new Mat(8, 19, MatType.CV_8UC3, new Scalar(blue, 10, 23));
        return image.ImEncode(".jpg");
    }

    static void Add(TarWriter writer, string name, byte[] data)
    {
        using var payload = new MemoryStream(data);
        writer.WriteEntry(new UstarTarEntry(TarEntryType.RegularFile, name) { DataStream = payload });
    }

    void Write(string split, string name, string file, int blue)
    {
        var directory = _directory.CreateSubdirectory(Path.Combine(split, name));
        using var image = new Mat(8, 19, MatType.CV_8UC3, new Scalar(blue, 0, 0));
        using var center = image.SubMat(new Rect(6, 0, 7, 8));
        center.SetTo(new Scalar(blue, 0, 177));
        File.WriteAllBytes(Path.Combine(directory.FullName, file), image.ImEncode(".png"));
    }

    /// <summary>Removes the isolated image fixtures for this test.</summary>
    public void Dispose() => _directory.Delete(recursive: true);
}
