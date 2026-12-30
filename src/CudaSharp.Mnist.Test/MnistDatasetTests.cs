using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using static CudaSharp.Mnist.MnistDataset;

[assembly: Parallelize(Scope = ExecutionScope.MethodLevel)]

namespace CudaSharp.Mnist.Test;

/// <summary>Exercises the shared MNIST and Fashion-MNIST readers without network or GPU access.</summary>
[TestClass]
public sealed class MnistDatasetTests : IDisposable
{
    readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();

    /// <summary>Checks that the training and benchmark paths agree on image and label order.</summary>
    [TestMethod]
    public void ReadsAlignedImagesAndLabels()
    {
        var pixels = new byte[2 * 28 * 28];
        pixels[28 * 28 + 28 + 2] = 193;
        var images = WriteIdx(TrainImagesFileName, [0x803, 2, 28, 28], pixels);
        var labels = WriteIdx(TrainLabelsFileName, [0x801, 2], [9, 0]);

        var batch = ReadSplit(_directory.FullName, TrainImagesFileName, TrainLabelsFileName);
        CollectionAssert.AreEqual(pixels, batch.Images.ToArray());
        CollectionAssert.AreEqual(new[] { 9, 0 }, batch.Labels.ToArray());
        Assert.AreEqual((byte)193, ParseImagesGz(images)[1, 1, 2]);
        Assert.AreEqual((byte)9, ParseLabelsGz(labels)[0]);
    }

    /// <summary>Rejects inconsistent image headers before allocating the payload.</summary>
    [TestMethod]
    [DataRow(0x801, 1, 28, 28)]
    [DataRow(0x803, 1, 14, 56)]
    [DataRow(0x803, 2, 28, 28)]
    public void RejectsInvalidImageHeader(int magic, int count, int rows, int columns)
    {
        WriteIdx(TrainImagesFileName, [magic, count, rows, columns], []);
        WriteIdx(TrainLabelsFileName, [0x801, 1], [3]);
        Assert.ThrowsExactly<InvalidDataException>(() =>
            ReadSplit(_directory.FullName, TrainImagesFileName, TrainLabelsFileName));
    }

    /// <summary>Rejects empty, oversized, truncated, out-of-range and overlong label payloads.</summary>
    [TestMethod]
    public void RejectsMalformedLabels()
    {
        string Labels(int count, params byte[] values) => WriteIdx(TrainLabelsFileName, [0x801, count], values);
        Assert.ThrowsExactly<InvalidDataException>(() => ParseLabelsGz(Labels(0)));
        Assert.ThrowsExactly<InvalidDataException>(() => ParseLabelsGz(Labels(60_001)));
        Assert.ThrowsExactly<EndOfStreamException>(() => ParseLabelsGz(Labels(2, 5)));
        Assert.ThrowsExactly<InvalidDataException>(() => ParseLabelsGz(Labels(1, 10)));
        Assert.ThrowsExactly<InvalidDataException>(() => ParseLabelsGz(Labels(1, 5, 6)));
    }

    /// <summary>Rejects an unrecognized cache before downloading missing files or overwriting local data.</summary>
    [TestMethod]
    [DataRow(MnistKind.Digits)]
    [DataRow(MnistKind.Fashion)]
    public async Task RejectsInvalidCache(MnistKind kind)
    {
        var path = WriteIdx(TrainLabelsFileName, [0x801, 1], [3]);
        await Assert.ThrowsExactlyAsync<InvalidDataException>(() => EnsureDatasetFiles(_directory.FullName, kind));
        Assert.HasCount(1, _directory.GetFiles());
        Assert.AreEqual((byte)3, ParseLabelsGz(path)[0]);
    }

    string WriteIdx(string name, int[] header, ReadOnlySpan<byte> data)
    {
        var path = Path.Combine(_directory.FullName, name);
        using var file = File.Create(path);
        using var gzip = new GZipStream(file, CompressionMode.Compress);
        Span<byte> field = stackalloc byte[sizeof(int)];
        foreach (var value in header)
        {
            BinaryPrimitives.WriteInt32BigEndian(field, value);
            gzip.Write(field);
        }
        gzip.Write(data);
        return path;
    }

    /// <summary>Removes the isolated IDX fixtures for this test.</summary>
    public void Dispose() => _directory.Delete(recursive: true);
}
