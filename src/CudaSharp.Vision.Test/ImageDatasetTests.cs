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

    /// <summary>A small local budget visits at most two equal-sized groups and can start inside a group.</summary>
    [TestMethod]
    public void GroupLocalSubsetsLimitReadsAndReplay()
    {
        var data = new ImageDataset(1024, ImageFormat.Planar8, 1, 1, 1,
            Enumerable.Repeat(64, 16).ToArray(), _ => throw new InvalidOperationException());
        var order = new int[data.Count];
        var replay = new int[data.Count];
        var crossesBoundary = false;
        for (var seed = 0; seed < 16; ++seed)
        {
            data.ShuffleForSampling(order, new Random(seed), groupLocal: true);
            data.ShuffleForSampling(replay, new Random(seed), groupLocal: true);
            CollectionAssert.AreEqual(order, replay);
            CollectionAssert.AreEquivalent(Enumerable.Range(0, data.Count).ToArray(), order);
            var reads = order[..64].Select(i => i / 64).Distinct().Count();
            Assert.IsTrue(reads <= 2);
            crossesBoundary |= reads == 2;
        }
        Assert.IsTrue(crossesBoundary);
    }

    /// <summary>Regrouping a sampled subset preserves draws, duplicates and within-group order.</summary>
    [TestMethod]
    public void SampledGroupsRemainContiguous()
    {
        var data = new ImageDataset(10, ImageFormat.Planar8, 1, 1, 1, [3, 2, 3, 2], _ => throw new InvalidOperationException());
        int[] draws = [5, 1, 6, 5, 8, 0];
        data.GroupDraws(draws, new Random(11));
        var a = Array.IndexOf(draws, 5);
        var b = Array.IndexOf(draws, 1);
        CollectionAssert.AreEqual(new[] { 5, 6, 5 }, draws[a..(a + 3)]);
        CollectionAssert.AreEqual(new[] { 1, 0 }, draws[b..(b + 2)]);
        CollectionAssert.Contains(draws, 8);
    }

    /// <summary>Imbalanced non-contiguous labels get equal representation and zero weights exclude samples.</summary>
    [TestMethod]
    public void BalancedAndWeightedSubsetsReplay()
    {
        int[] labels = [3, 3, 3, 3, 3, 8, 8, 9];
        var balanced = ImageSamplers.Balanced(labels, samplesPerEpoch: 6);
        var order = new int[labels.Length];
        var count = balanced(default, new Random(31), [], order);
        var draws = order[..count];
        CollectionAssert.AreEquivalent(new[] { 3, 3, 8, 8, 9, 9 }, draws.Select(i => labels[i]).ToArray());
        Assert.AreEqual(5, draws.Distinct().Count());
        balanced(default, new Random(31), [], order);
        CollectionAssert.AreEqual(draws, order[..count]);

        var weighted = ImageSamplers.Weighted([0, 0, 2, 0, 0, 0, 0, 0], samplesPerEpoch: 5);
        count = weighted(default, new Random(17), [], order);
        CollectionAssert.AreEqual(new[] { 2, 2, 2, 2, 2 }, order[..count]);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => ImageSamplers.Weighted([0, 0]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => ImageSamplers.Weighted([1, float.NaN]));
        Assert.ThrowsExactly<ArgumentException>(() => weighted(default, new Random(17), [], new int[7]));
    }

    /// <summary>Hard replay samples actual dataset indices, not positions in the previous epoch.</summary>
    [TestMethod]
    public void HardReplayMixesHighLossWithFreshSamples()
    {
        var policy = ImageSamplers.ReplayHard(0.5, candidates: 32, samplesPerEpoch: 6);
        ImageSample[] previous = [new(7, 1, 10, true), new(3, 0, 0, false)];
        var order = Enumerable.Range(0, 8).ToArray();
        var count = policy(default, new Random(13), [], order);
        CollectionAssert.AreEqual(new[] { 0, 1, 2, 3, 4, 5 }, order[..count]);
        count = policy(default, new Random(13), previous, order);
        CollectionAssert.AreEquivalent(new[] { 7, 7, 7, 3, 4, 5 }, order[..count]);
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
