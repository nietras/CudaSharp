using System.IO;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.Mnist.Test;

/// <summary>Checks the two CIFAR binary layouts without external data.</summary>
[TestClass]
public sealed class CifarDatasetTests
{
    /// <summary>Distinguishes fine and coarse labels and preserves planar RGB records.</summary>
    [TestMethod]
    [DataRow(10, 1)]
    [DataRow(100, 2)]
    public void ReadsRecords(int classes, int header)
    {
        const int size = 3072;
        var bytes = new byte[2 * (header + size)];
        bytes[header - 1] = (byte)(classes - 1);
        bytes[header] = 217;
        bytes[header + 1024] = 12;
        bytes[header + size + header - 1] = 4;
        bytes[^1] = 19;
        var images = new byte[size * 2];
        var labels = new int[2];
        using var stream = new MemoryStream(bytes);
        CifarDataset.ReadRecords(stream, classes, images, labels);
        CollectionAssert.AreEqual(new[] { classes - 1, 4 }, labels);
        Assert.AreEqual((byte)217, images[0]);
        Assert.AreEqual((byte)12, images[1024]);
        Assert.AreEqual((byte)19, images[^1]);
        stream.Position = 0;
        stream.SetLength(bytes.Length - 1);
        Assert.ThrowsExactly<EndOfStreamException>(() => CifarDataset.ReadRecords(stream, classes, images, labels));
        stream.Position = 0;
        bytes[0] = 20;
        Assert.ThrowsExactly<InvalidDataException>(() => CifarDataset.ReadRecords(stream, classes, images, labels));
    }
}
