using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.Vision.Test;

/// <summary>Checks encoded image boundaries and indexed batch reads without a device.</summary>
[TestClass]
public sealed class ImageDatasetTests
{
    /// <summary>Each compressed group is visited once, including short groups and replay of a reused order buffer.</summary>
    [TestMethod]
    public void GroupedShufflePreservesLocalityAndReplays()
    {
        var data = Grouped([5, 2, 1, 4]);
        var order = new int[data.Count];
        data.Shuffle(order, new Random(71));
        CollectionAssert.AreEquivalent(Enumerable.Range(0, data.Count).ToArray(), order);
        foreach (var (start, length) in new[] { (0, 5), (5, 2), (7, 1), (8, 4) })
        {
            var positions = Enumerable.Range(start, length).Select(i => Array.IndexOf(order, i)).ToArray();
            Assert.AreEqual(length, positions.Max() - positions.Min() + 1);
        }
        var first = order.ToArray();
        data.Shuffle(order, new Random(72));
        CollectionAssert.AreNotEqual(first, order);
        data.Shuffle(order, new Random(71));
        CollectionAssert.AreEqual(first, order);
        Assert.ThrowsExactly<ArgumentException>(() => Grouped([5, 6]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => Grouped([5, 0, 7]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => Grouped([5, 8]));

        static ImageDataset Grouped(int[] sizes) =>
            new(12, ImageFormat.Planar8, 1, 1, 1, sizes, _ => throw new InvalidOperationException());
    }

    /// <summary>Exercises both SIMD-sized chunks and per-image padding with values straddling the threshold.</summary>
    [TestMethod]
    [DataRow(35)]
    [DataRow(40)]
    public void PacksAndGathersWholeImages(int width)
    {
        var source = new byte[3 * width];
        Array.Fill(source, (byte)127);
        source[width - 1] = 128;
        source[width] = 255;
        source[width + 31] = 128;
        source[2 * width + 32] = 200;
        var packed = new ImageBatch(source, new[] { 4, 5, 6 }).PackBits();
        var data = ImageDataset.FromMemory(packed, ImageFormat.Bit1, 1, 1, width);
        var images = new byte[15];
        var labels = new int[3];
        data.ReadBatch(new[] { 2, 0, 1 }, images, labels);
        CollectionAssert.AreEqual(new[] { 6, 4, 5 }, labels);
        CollectionAssert.AreEqual(new byte[] { 0, 0, 0, 0, 1, 0, 0, 0, 0, (byte)(width == 35 ? 4 : 128),
            1, 0, 0, 128, 0 }, images);
        var tail = packed.Slice(1, 2);
        CollectionAssert.AreEqual(new[] { 5, 6 }, tail.Labels.ToArray());
        Assert.IsTrue(tail.Images.Span[..5].SequenceEqual(images.AsSpan(10)));
    }

    /// <summary>Rejects partial records and out-of-range indices before a reader can write any output.</summary>
    [TestMethod]
    public void RejectsInvalidBatchBeforeReading()
    {
        var batch = new ImageBatch(new byte[6], new[] { 0, 1 });
        Assert.ThrowsExactly<ArgumentException>(() => ImageDataset.FromMemory(batch, ImageFormat.Bgr24, 1, 1, 3));
        Assert.ThrowsExactly<ArgumentException>(() => ImageDataset.FromMemory(batch, ImageFormat.Planar8, 1, 2, 3));
        var data = new ImageDataset(2, ImageFormat.Planar8, 1, 1, 3, (_, _, _, _) => Assert.Fail());
        Assert.ThrowsExactly<ArgumentException>(() => data.ReadBatch(new[] { 0, 2 }, new byte[6], new int[2]));
        Assert.ThrowsExactly<ArgumentException>(() => data.ReadBatch(new[] { 0, 1 }, new byte[5], new int[2]));
    }
}
