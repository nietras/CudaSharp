using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using static CudaSharp.Vision.Layers;

namespace CudaSharp.Vision.Test;

/// <summary>Checks graph composition and inspection before allocating a device or reading data.</summary>
[TestClass]
public sealed class LayersTests
{
    /// <summary>A single definition can infer different channel counts and rectangular input shapes.</summary>
    [TestMethod]
    public void RebindsBlocksWithoutSharingParameters()
    {
        var block = Sequential(DepthwiseConv2D(padding: 1, bias: false), BatchNorm(), ReLU());
        var model = Sequential(Repeat(2, Residual(block)), GlobalAveragePool2D(), Dense(4));
        var gray = model.Bind(Data(1, 7, 13));
        var color = model.Bind(Data(3, 8, 6));
        var layers = color.TopologicalOrder();
        var convolutions = layers.Where(l => l.Op == VisionLayer.Operation.Conv).ToArray();
        Assert.HasCount(2, convolutions);
        Assert.AreEqual(3, convolutions[0].Groups);
        Assert.AreEqual(2 * (9 + 2) + 8, gray.TopologicalOrder().Sum(l => l.ParameterCount));
        Assert.AreEqual(2 * (27 + 6) + 16, layers.Sum(l => l.ParameterCount));
        var summary = color.Summary();
        StringAssert.Contains(summary, "3 x 8 x 6");
        StringAssert.Contains(summary, "Total parameters: 82");

        static ImageDataset Data(int channels, int height, int width) =>
            new(3, ImageFormat.Planar8, channels, height, width, (_, _, _, _) => Assert.Fail());
    }

    /// <summary>Validates residual shapes and rejects modules returning an unrelated graph.</summary>
    [TestMethod]
    public void ChecksBranchInputsAndProjection()
    {
        var input = VisionLayer.Input(3, 9, 13);
        var block = Conv2D(8, stride: 2, padding: 1);
        Assert.ThrowsExactly<ArgumentException>(() => input.Apply(Residual(block)));
        var projected = input.Apply(Residual(block, projection: Conv2D(8, 1, stride: 2)));
        Assert.AreEqual((8, 5, 7), (projected.Channels, projected.Height, projected.Width));
        var foreign = VisionLayer.Input(3, 9, 13);
        Assert.ThrowsExactly<ArgumentException>(() => input.Apply(Sequential(ReLU(), _ => foreign)));
    }

    /// <summary>Parallel branches see the same input, and each repeated block infers its new width.</summary>
    [TestMethod]
    public void ConcatenatedBranchesSupportGrowingBlocks()
    {
        var input = VisionLayer.Input(3, 7, 11);
        var grow = Concat(Identity(), Conv2D(4, 1), Conv2D(8, padding: 1));
        var output = input.Apply(Repeat(2, grow));
        Assert.AreEqual((27, 7, 11), (output.Channels, output.Height, output.Width));
        var widths = output.TopologicalOrder().Where(x => x.Op == VisionLayer.Operation.Conv)
            .Select(x => x.Source!.Channels).ToArray();
        CollectionAssert.AreEqual(new[] { 3, 3, 15, 15 }, widths);
        Assert.ThrowsExactly<ArgumentException>(() => input.Apply(Concat(Identity(), MaxPool2D())));
        Assert.ThrowsExactly<ArgumentException>(() => input.Concat(VisionLayer.Input(2, 7, 11)));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => Concat(Identity()));
    }
}
