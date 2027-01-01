using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using static CudaSharp.Vision.Layers;
using static CudaSharp.nvcuda;

[assembly: DoNotParallelize]

namespace CudaSharp.Vision.Test;

/// <summary>End-to-end tests for <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</summary>
[TestClass]
public class VisionTrainerTests
{
    /// <summary>The preset keeps the reference parameter count and downsampling at both training sizes.</summary>
    [TestMethod]
    [DataRow(160)]
    [DataRow(192)]
    public void FfcvResNet18Shapes(int size)
    {
        var model = VisionLayer.Input(3, size, size).Apply(VisionModels.FfcvResNet18(1000));
        var layers = model.TopologicalOrder();
        Assert.AreEqual(11_689_512, layers.Sum(x => x.ParameterCount));
        Assert.AreEqual(1000, model.Elements);
        Assert.AreEqual(3, layers.Count(x => x.Op == VisionLayer.Operation.Blur));
        foreach (var (channels, stride) in new[] { (64, 4), (128, 8), (256, 16), (512, 32) })
        {
            var side = size / stride;
            Assert.AreEqual(2, layers.Count(x => x.Op == VisionLayer.Operation.Add &&
                x.Channels == channels && x.Width == side && x.Height == side));
        }
    }

    /// <summary>A shared max receives all four padded-window gradients through the fixed blur.</summary>
    [TestMethod]
    public void FfcvPoolingAccumulatesOverlappingGradients()
    {
        RequireDevice();
        var output = VisionLayer.Input(1, 4, 4).PositionEmbedding().MaxPool2D(3, 2, 1)
            .Blur2D().GlobalAveragePool2D().Dense(1, bias: false);
        using var trainer = new VisionTrainer(output, 1, new Sgd(), VisionLoss.MeanSquaredError);
        var (positions, weight) = Parameters();
        const int center = 5;
        const float coefficient = 9f / 16;
        var images = new float[16];
        images[center] = 1;
        var expected = (1 + positions[center]) * coefficient * weight;
        var actual = new float[1];
        trainer.Predict(images, actual);
        Assert.AreEqual(expected, actual[0], 1e-6f);
        CheckOnnx(trainer, images, 1, 1, 4, 4);

        const float rate = 0.1f;
        trainer.Train(new VisionBatch(images, new float[1]), rate);
        var (updated, _) = Parameters();
        var gradient = 2 * expected * coefficient * weight;
        Assert.AreEqual(positions[center] - rate * gradient, updated[center], 1e-6f);
        Assert.AreEqual(positions[0], updated[0]);

        (float[] Positions, float Weight) Parameters()
        {
            using var stream = new MemoryStream();
            trainer.ExportOnnx(stream);
            var initializer = Onnx.ModelProto.Parser.ParseFrom(stream.ToArray()).Graph.Initializer;
            var position = initializer.Single(x => x.Name.EndsWith(".positions", StringComparison.Ordinal));
            var weights = initializer.Single(x => x.Name.EndsWith(".weights", StringComparison.Ordinal));
            return (MemoryMarshal.Cast<byte, float>(position.RawData.Span).ToArray(),
                MemoryMarshal.Read<float>(weights.RawData.Span));
        }
    }

    /// <summary>FP16 smoothed cross-entropy and momentum can continue across a spatial resize.</summary>
    [TestMethod]
    public void FfcvNumericsSurviveSpatialResize()
    {
        RequireDevice();
        cuDeviceGet(out var device, 0).Ok();
        if (device.GetArchitecture() < 80)
        {
            Assert.Inconclusive("FP16 vision training requires compute capability 8.0.");
        }
        var numerics = new VisionTrainingNumerics(0.1f, DynamicLossScaling: true);
        using var state = new MemoryStream();
        float[] scores = new float[6];
        using (var trainer = Compile(4))
        {
            var pixels = Enumerable.Repeat(0.25f, 32).ToArray();
            trainer.Predict(pixels, scores);
            int[] labels = [0, 1];
            var loss = 0d;
            for (var n = 0; n < labels.Length; ++n)
            {
                var row = scores.AsSpan(3 * n, 3);
                loss -= 0.9 * Math.Log(row[labels[n]]) +
                    0.1 / 3 * (Math.Log(row[0]) + Math.Log(row[1]) + Math.Log(row[2]));
            }
            var metrics = trainer.Train(new VisionBatch(pixels, new float[] { 1, 0, 0, 0, 1, 0 }), 0.01f);
            Assert.AreEqual(loss / labels.Length, metrics.Loss, 0.0001);
            var updated = new float[scores.Length];
            trainer.Predict(pixels, updated);
            Assert.IsFalse(updated.SequenceEqual(scores));
            trainer.SaveForResize(state);
        }
        using (var different = Compile(8, classes: 4))
        {
            state.Position = 0;
            Assert.ThrowsExactly<InvalidDataException>(() => different.RestoreForResize(state));
        }
        using var resized = Compile(8);
        state.Position = 0;
        resized.RestoreForResize(state);
        Assert.AreEqual(1, resized.Updates);
        using var saved = new MemoryStream();
        resized.SaveForResize(saved);
        CollectionAssert.AreEqual(state.ToArray(), saved.ToArray());
        var next = resized.Train(new VisionBatch(Images(128), new float[] { 0, 1, 0, 0, 0, 1 }), 0.01f);
        Assert.IsTrue(double.IsFinite(next.Loss));
        Assert.AreEqual(2, resized.Updates);

        VisionTrainer Compile(int size, int classes = 3)
        {
            var output = VisionLayer.Input(1, size, size).MaxPool2D(3, 2, 1)
                .Blur2D().GlobalAveragePool2D().Dense(classes);
            return new VisionTrainer(output, 2, new Sgd(0.9f), VisionPrecision.Float16, numerics);
        }
    }

    /// <summary>Checks tiled attention and all three projected gradients against independent CPU attention.</summary>
    [TestMethod]
    [DataRow(VisionPrecision.Float32)]
    [DataRow(VisionPrecision.BFloat16)]
    [DataRow(VisionPrecision.Float16)]
    public void AttentionMatchesCpuWithPartialTiles(VisionPrecision precision)
    {
        RequireDevice();
        cuDeviceGet(out var device, 0).Ok();
        if (precision != VisionPrecision.Float32 && device.GetArchitecture() < 80)
        {
            Assert.Inconclusive("Tensor Core attention requires compute capability 8.0.");
        }
        const int area = 21, heads = 2, width = 17, channels = heads * width, count = 2;
        const int elements = 3 * channels * area;
        var input = VisionLayer.Input(3 * channels, 3, 7);
        var output = input.PositionEmbedding().ScaledDotProductAttention(heads).GlobalAveragePool2D();
        using var trainer = new VisionTrainer(output, 3, new Sgd(), precision, VisionLoss.MeanSquaredError);
        var images = Images(count * elements).Select(x => 2 * x - 1).ToArray();
        var targets = Images(count * channels);
        var positions = Positions();
        var expected = Reference();
        var actual = new float[count * channels];
        trainer.Predict(images, actual);
        var tolerance = precision == VisionPrecision.BFloat16 ? 0.003 : 0.0006;
        for (var i = 0; i < actual.Length; ++i)
        {
            Assert.AreEqual(expected[i], actual[i], tolerance);
        }
        const float rate = 0.25f, step = 0.001f;
        var metrics = trainer.Train(new VisionBatch(images, targets), rate);
        Assert.AreEqual(Loss(expected), metrics.Loss, tolerance);
        var updated = Positions();
        foreach (var projection in new[] { 0, 1, 2 })
        {
            foreach (var channel in new[] { 0, width - 1, width + 1, channels - 1 })
            {
                var i = (projection * channels + channel) * area + area - 2;
                var saved = positions[i];
                positions[i] = saved + step;
                var high = Loss(Reference());
                positions[i] = saved - step;
                var low = Loss(Reference());
                positions[i] = saved;
                var gradient = (high - low) / (2 * step);
                var gradientTolerance = precision == VisionPrecision.BFloat16 ? 0.000004 : 0.000001;
                Assert.AreEqual(gradient, (saved - updated[i]) / rate,
                    gradientTolerance + 0.03 * Math.Abs(gradient), $"projection {projection}, channel {channel}");
            }
        }
        if (precision == VisionPrecision.Float32)
        {
            CheckOnnx(trainer, images, count, 3 * channels, 3, 7);
        }

        float[] Positions()
        {
            using var stream = new MemoryStream();
            trainer.ExportOnnx(stream);
            var initializer = Onnx.ModelProto.Parser.ParseFrom(stream.ToArray()).Graph.Initializer
                .Single(x => x.Name.EndsWith(".positions", StringComparison.Ordinal));
            return MemoryMarshal.Cast<byte, float>(initializer.RawData.Span).ToArray();
        }

        double Loss(double[] values) =>
            values.Select((value, i) => (value - targets[i]) * (value - targets[i])).Average();

        double[] Reference()
        {
            var result = new double[count * channels];
            var probability = new double[area];
            for (var n = 0; n < count; ++n)
            {
                for (var h = 0; h < heads; ++h)
                {
                    for (var q = 0; q < area; ++q)
                    {
                        for (var k = 0; k < area; ++k)
                        {
                            double dot = 0;
                            for (var d = 0; d < width; ++d)
                            {
                                dot += Value(n, h, 0, d, q) * Value(n, h, 1, d, k);
                            }
                            probability[k] = Math.Exp(dot / Math.Sqrt(width));
                        }
                        var denominator = probability.Sum() * area;
                        for (var d = 0; d < width; ++d)
                        {
                            for (var k = 0; k < area; ++k)
                            {
                                result[n * channels + h * width + d] +=
                                    probability[k] * Value(n, h, 2, d, k) / denominator;
                            }
                        }
                    }
                }
            }
            return result;
        }

        double Value(int n, int h, int bank, int d, int token)
        {
            var offset = ((bank * heads + h) * width + d) * area + token;
            return (double)images[n * elements + offset] + positions[offset];
        }
    }

    /// <summary>Checks residual transformer training, deterministic replay, and ONNX normalization and GELU.</summary>
    [TestMethod]
    public void TransformerBlockTrainsAndExports()
    {
        RequireDevice();
        var input = VisionLayer.Input(3, 8, 12);
        var patches = input.Conv2D(8, 4, 4).PositionEmbedding();
        var attention = patches.LayerNorm().Conv2D(24, 1).ScaledDotProductAttention(2).Conv2D(8, 1);
        var residual = attention.Plus(patches);
        var mlp = residual.LayerNorm().Conv2D(16, 1).Gelu().Conv2D(8, 1);
        var model = mlp.Plus(residual).LayerNorm().GlobalAveragePool2D().Dense(4);
        using var trainer = new VisionTrainer(model, 3);
        var images = Images(2 * input.Elements);
        var batch = new VisionBatch(images, new float[] { 1, 0, 0, 0, 0, 0, 1, 0 });
        using var state = new MemoryStream();
        trainer.Save(state);
        var first = trainer.Train(batch, 0.005f);
        for (var i = 0; i < 10; ++i)
        {
            trainer.Train(batch, 0.005f);
        }
        Assert.IsLessThan(first.Loss, trainer.Evaluate(batch).Loss);
        CheckOnnx(trainer, images, 2, 3, 8, 12);
        state.Position = 0;
        trainer.Restore(state);
        Assert.AreEqual(first, trainer.Train(batch, 0.005f));
    }

    /// <summary>Checks blocked convolution weights and input adjoints on incomplete sample tiles.</summary>
    [TestMethod]
    [DataRow(VisionPrecision.BFloat16, 1, 1)]
    [DataRow(VisionPrecision.Float16, 1, 1)]
    [DataRow(VisionPrecision.BFloat16, 3, 1)]
    [DataRow(VisionPrecision.Float16, 3, 2)]
    [DataRow(VisionPrecision.Float16, 7, 2)]
    public void BlockedConvolutionMatchesWarpTiles(VisionPrecision precision, int kernel, int stride)
    {
        RequireDevice();
        cuDeviceGet(out var device, 0).Ok();
        if (device.GetArchitecture() < 80)
        {
            Assert.Inconclusive("Tensor Core projections require compute capability 8.0.");
        }
        var phased = kernel == 3 && stride == 2;
        var input = VisionLayer.Input(kernel == 7 ? 3 : kernel == 1 ? 128 : 64, phased ? 14 : 13, phased ? 16 : 15);
        var features = kernel == 7 ? input : input.PositionEmbedding();
        var convolved = features.Conv2D(160, kernel, stride, kernel / 2);
        if (phased)
        {
            convolved = convolved.Plus(features.Conv2D(160, 1, stride));
        }
        var model = convolved.GlobalAveragePool2D();
        Assert.IsTrue(new VisionPlan(model, true, VisionLoss.MeanSquaredError, new Sgd(), precision)
            .Steps.Any(x => x.Blocked));
        using var blocked = new VisionTrainer(model, 5, new Sgd(), precision, VisionLoss.MeanSquaredError);
        using var baseline = new VisionTrainer(model, 5, new Sgd(), precision, VisionLoss.MeanSquaredError, fuse: false);
        foreach (var count in new[] { 5, 3, 5 })
        {
            var images = Images(count * input.Elements);
            var targets = Images(count * model.Elements);
            var batch = new VisionBatch(images, targets);
            Assert.AreEqual(baseline.Train(batch, 0.03f), blocked.Train(batch, 0.03f));
            baseline.Predict(images, targets);
            var actual = new float[targets.Length];
            blocked.Predict(images, actual);
            CollectionAssert.AreEqual(targets, actual);
        }
        AssertSgdParameters(baseline, blocked, phased ? 1e-7f : 0f);
    }

    /// <summary>Large stem batches keep weight updates correct when work is split differently.</summary>
    [TestMethod]
    public void BlockedStemWeightSplitsMatchWarpTiles()
    {
        RequireDevice();
        cuDeviceGet(out var device, 0).Ok();
        if (device.GetArchitecture() < 80)
        {
            Assert.Inconclusive("Tensor Core convolution requires compute capability 8.0.");
        }
        const int count = 160;
        var input = VisionLayer.Input(3, 13, 15);
        var model = input.Conv2D(64, 7, 2, 3).GlobalAveragePool2D();
        using var baseline = new VisionTrainer(model, count, new Sgd(), VisionPrecision.Float16,
            VisionLoss.MeanSquaredError, fuse: false);
        using var blocked = new VisionTrainer(model, count, new Sgd(), VisionPrecision.Float16, VisionLoss.MeanSquaredError);
        var batch = new VisionBatch(Images(count * input.Elements), Images(count * model.Elements));
        Assert.AreEqual(baseline.Train(batch, 0.1f), blocked.Train(batch, 0.1f));
        AssertSgdParameters(baseline, blocked, 1e-6f);
    }

    static void AssertSgdParameters(VisionTrainer baseline, VisionTrainer blocked, float tolerance)
    {
        using var expected = new MemoryStream();
        using var actual = new MemoryStream();
        baseline.Save(expected);
        blocked.Save(actual);
        var parameterBytes = blocked.ParameterCount * sizeof(float);
        var expectedWeights = MemoryMarshal.Cast<byte, float>(expected.ToArray().AsSpan(^parameterBytes));
        var actualWeights = MemoryMarshal.Cast<byte, float>(actual.ToArray().AsSpan(^parameterBytes));
        for (var i = 0; i < expectedWeights.Length; ++i)
        {
            Assert.AreEqual(expectedWeights[i], actualWeights[i], tolerance);
        }
    }

    /// <summary>Mixed precision preserves predictions and SGD updates on spatial and channel tails.</summary>
    [TestMethod]
    [DataRow(VisionPrecision.BFloat16, 1)]
    [DataRow(VisionPrecision.Float16, 1)]
    [DataRow(VisionPrecision.BFloat16, 3)]
    [DataRow(VisionPrecision.Float16, 3)]
    public void MixedPrecisionTensorTilesMatchFloat32(VisionPrecision precision, int kernel)
    {
        RequireDevice();
        cuDeviceGet(out var device, 0).Ok();
        if (device.GetArchitecture() < 80)
        {
            Assert.Inconclusive("Tensor Core training requires compute capability 8.0 or later.");
        }
        const int count = 9;
        var input = VisionLayer.Input(19, 9, 15);
        var features = input.Conv2D(21, 1).Swish();
        var model = kernel == 1
            ? features.GlobalAveragePool2D().Dense(17)
            : features.Conv2D(23, kernel, stride: 2, padding: 1).Swish().Dense(17);
        using var baseline = new VisionTrainer(model, 10, new Sgd(), VisionLoss.MeanSquaredError);
        using var mixed = new VisionTrainer(model, 10, new Sgd(), precision, VisionLoss.MeanSquaredError);
        var images = Images(count * mixed.InputSize);
        var targets = Images(count * mixed.OutputSize);
        var expected = new float[targets.Length];
        var actual = new float[targets.Length];
        baseline.Predict(images, expected);
        mixed.Predict(images, actual);
        var predictionTolerance = precision == VisionPrecision.BFloat16 ? 0.006 : 0.005;
        Assert.IsLessThan(predictionTolerance, RelativeError(expected, actual));
        var before = Weights(mixed);
        var batch = new VisionBatch(images, targets);
        baseline.Train(batch, 0.1f);
        mixed.Train(batch, 0.1f);
        var expectedUpdate = Weights(baseline);
        var actualUpdate = Weights(mixed);
        for (var i = 0; i < before.Length; ++i)
        {
            expectedUpdate[i] -= before[i];
            actualUpdate[i] -= before[i];
        }
        Assert.IsLessThan(0.03, RelativeError(expectedUpdate, actualUpdate));
        using var checkpoint = new MemoryStream();
        mixed.Save(checkpoint);
        mixed.Predict(images, expected);
        mixed.Train(batch, 0.1f);
        var trained = Weights(mixed);
        checkpoint.Position = 0;
        mixed.Restore(checkpoint);
        mixed.Predict(images, actual);
        CollectionAssert.AreEqual(expected, actual);
        mixed.Train(batch, 0.1f);
        CollectionAssert.AreEqual(trained, Weights(mixed));

        static float[] Weights(VisionTrainer trainer)
        {
            using var state = new MemoryStream();
            trainer.Save(state);
            var bytes = state.ToArray();
            return MemoryMarshal.Cast<byte, float>(bytes.AsSpan(^(trainer.ParameterCount * sizeof(float)))).ToArray();
        }

        static double RelativeError(float[] expected, float[] actual)
        {
            double error = 0, scale = 0;
            for (var i = 0; i < expected.Length; ++i)
            {
                var difference = expected[i] - actual[i];
                error += difference * difference;
                scale += expected[i] * expected[i];
            }
            return Math.Sqrt(error / scale);
        }
    }

    /// <summary>Trains a composed model and restores it into its equivalent fluent graph for inference.</summary>
    [TestMethod]
    public void ComposedClassifierRoundTripsThroughFluentGraph()
    {
        RequireDevice();
        var bytes = new byte[13 * 8 * 12];
        new Random(51).NextBytes(bytes);
        var labels = Enumerable.Range(0, 13).Select(i => i % 3).ToArray();
        var all = new ImageBatch(bytes, labels);
        var train = ImageDataset.FromMemory(all.Slice(0, 9), ImageFormat.Planar8, 1, 8, 12);
        var validation = ImageDataset.FromMemory(all.Slice(9, 4), ImageFormat.Planar8, 1, 8, 12);
        var model = Sequential(Conv2D(4, padding: 1), ReLU(), MaxPool2D(),
            Residual(Sequential(DepthwiseConv2D(padding: 1), BatchNorm(), ReLU())),
            GlobalAveragePool2D(), Dense(3));
        using var trainer = model.Compile(train, batchSize: 4);
        var best = trainer.FitImages(train, validation, epochs: 3, peakRate: 0.005f);
        Assert.AreEqual(best.Validation, trainer.EvaluateImages(validation));
        Assert.AreEqual(3 * best.Epoch, trainer.Updates);
        var expected = new float[13 * 3];
        trainer.PredictImages(bytes, ImageFormat.Planar8, expected);
        Assert.AreEqual(3 * best.Epoch, trainer.Updates);
        using var checkpoint = new MemoryStream();
        trainer.Save(checkpoint);
        var stem = VisionLayer.Input(1, 8, 12).Conv2D(4, padding: 1).ReLU().MaxPool2D();
        var residual = stem.Conv2D(4, padding: 1, groups: 4).BatchNorm().ReLU();
        var output = stem.Plus(residual).GlobalAveragePool2D().Dense(3);
        using var restored = new VisionTrainer(output, 13, fuse: false);
        checkpoint.Position = 0;
        restored.Restore(checkpoint);
        var actual = new float[expected.Length];
        var images = Array.ConvertAll(bytes, x => x * (1f / 255));
        restored.Predict(images, actual);
        for (var i = 0; i < expected.Length; ++i)
        {
            Assert.AreEqual(expected[i], actual[i], 1e-5f);
        }
        CheckOnnx(restored, images, 13, 1, 8, 12);
    }

    /// <summary>Concatenating a shared branch twice must sum both gradients, even when the first
    /// outer branch is the raw input and only the second branch has trainable parameters.</summary>
    [TestMethod]
    public void ConcatAccumulatesSharedBranchGradients()
    {
        RequireDevice();
        var input = VisionLayer.Input(1, 1, 1);
        var projected = input.Dense(1, bias: false);
        var model = input.Concat(projected.Concat(projected));
        using var trainer = new VisionTrainer(model, 3, new Sgd(), VisionLoss.MeanSquaredError);
        float[] images = [1, -2];
        float[] targets = [1, 0, 2, -2, 1, -1];
        var predictions = new float[6];
        trainer.Predict(images, predictions);
        var weight = predictions[1];
        var gradient = (weight + weight - 2 - 2 * (-4 * weight)) / 3;
        trainer.Train(new(images, targets), 0.1f);
        trainer.Predict(images, predictions);
        for (var n = 0; n < images.Length; ++n)
        {
            Assert.AreEqual(images[n], predictions[n * 3]);
            Assert.AreEqual(images[n] * (weight - 0.1f * gradient), predictions[n * 3 + 1], 1e-6f);
            Assert.AreEqual(predictions[n * 3 + 1], predictions[n * 3 + 2]);
        }
        CheckOnnx(trainer, images, 2, 1, 1, 1);
    }

    /// <summary>Checks per-image channel order through a multi-scale classifier with a partial batch.</summary>
    [TestMethod]
    public void MultiBranchClassifierExportsInChannelOrder()
    {
        RequireDevice();
        var branches = Concat(Identity(), Conv2D(4, 1), Sequential(Conv2D(6, padding: 1), BatchNorm(), ReLU()));
        var model = Sequential(branches, Conv2D(5, 1), GlobalAveragePool2D(), Dense(3));
        var input = VisionLayer.Input(2, 7, 11);
        using var trainer = new VisionTrainer(input.Apply(model), 5);
        var images = Images(3 * input.Elements);
        trainer.Train(new(images, new float[] { 1, 0, 0, 0, 1, 0, 0, 0, 1 }), 0.01f);
        CheckOnnx(trainer, images, 3, 2, 7, 11);
    }

    /// <summary>Checks tiled input channels and separate bias blocks against a grouped linear SGD step.</summary>
    [TestMethod]
    public void TiledGroupedWeightGradientsMatchCpu()
    {
        RequireDevice();
        const int count = 9, outputs = 4, features = 8 * 3 * 3;
        const float rate = 0.03f;
        var model = VisionLayer.Input(16, 3, 3).Conv2D(outputs, groups: 2);
        using var trainer = new VisionTrainer(model, count, new Sgd(), VisionLoss.MeanSquaredError);
        var images = Images(count * 2 * features);
        var targets = Images(count * outputs);
        var before = new float[targets.Length];
        var after = new float[targets.Length];
        trainer.Predict(images, before);
        trainer.Train(new(images, targets), rate);
        trainer.Predict(images, after);
        for (var i = 0; i < after.Length; ++i)
        {
            var channel = i % outputs;
            var group = channel / 2;
            double expected = before[i];
            for (var n = 0; n < count; ++n)
            {
                var j = n * outputs + channel;
                double dot = 1; // The bias adds a constant feature.
                for (var k = 0; k < features; ++k)
                {
                    dot += images[(i / outputs * 2 + group) * features + k] * images[(n * 2 + group) * features + k];
                }
                expected -= rate * 2 * (before[j] - targets[j]) * dot / targets.Length;
            }
            Assert.AreEqual(expected, after[i], 1e-5);
        }
    }

    /// <summary>Checks pooling decisions and filter offsets where a tile ends at a group boundary.</summary>
    [TestMethod]
    public void TiledGroupedPoolingMatchesSeparateForwardAndBackward()
    {
        RequireDevice();
        var model = VisionLayer.Input(6, 11, 9).Conv2D(12, padding: 1, groups: 2)
            .ReLU().MaxPool2D().GlobalAveragePool2D();
        using var fused = new VisionTrainer(model, 3, new Sgd(), VisionLoss.MeanSquaredError);
        using var separate = new VisionTrainer(model, 3, new Sgd(), VisionLoss.MeanSquaredError, fuse: false);
        var images = Images(3 * fused.InputSize);
        var batch = new VisionBatch(images, Images(3 * fused.OutputSize));
        Assert.AreEqual(separate.Train(batch, 0.05f), fused.Train(batch, 0.05f));
        var expected = new float[batch.Targets.Length];
        var actual = new float[expected.Length];
        separate.Predict(images, expected);
        fused.Predict(images, actual);
        for (var i = 0; i < expected.Length; ++i)
        {
            Assert.AreEqual(expected[i], actual[i], 1e-6f);
        }
        CheckOnnx(fused, images, 3, 6, 11, 9);
    }

    /// <summary>Checks padded max pooling with signed activations at capacity and on the final partial batch.</summary>
    [TestMethod]
    public void ColorBlocksMatchUnfused()
    {
        RequireDevice();
        var net = VisionModels.AirbenchSmall(VisionLayer.Input(3, 32, 32), 10);
        using var fused = new VisionTrainer(net, 160);
        using var reference = new VisionTrainer(net, 160, fuse: false);
        var pixels = new byte[160 * fused.InputSize];
        new Random(9).NextBytes(pixels);
        ImageBatch[] batches = [new(pixels, new int[160]), new(pixels.AsMemory(0, 3 * fused.InputSize), new int[3])];
        var a = fused.TrainImages(batches, ImageFormat.Planar8, _ => 0.001f);
        var b = reference.TrainImages(batches, ImageFormat.Planar8, _ => 0.001f);
        Assert.AreEqual(b.Loss, a.Loss, 0.001);
        CheckOnnx(fused, Images(3 * fused.InputSize), 3, 3, 32, 32);
    }

    /// <summary>Checks the one-epoch model's hidden dense layer and exported inference.</summary>
    [TestMethod]
    public void FastMnistTrainsAndExports()
    {
        RequireDevice();
        var input = VisionLayer.Input(1, 28, 28);
        var model = VisionModels.FastMnist(input, 10);
        using var trainer = new VisionTrainer(model, 3);
        var pixels = new byte[3 * trainer.InputSize];
        new Random(2).NextBytes(pixels);
        ImageBatch[] batches = [new(pixels, new[] { 1, 5, 9 })];
        trainer.TrainImages(batches, ImageFormat.Planar8, _ => 0.001f);
        CheckOnnx(trainer, Images(pixels.Length), 3, 1, 28, 28);
    }

    /// <summary>Verifies shape checks and that fusion never removes shared intermediates.</summary>
    [TestMethod]
    public void PlanRespectsResidualEdges()
    {
        var input = VisionLayer.Input(3, 13, 17);
        var conv = input.Conv2D(6, groups: 3);
        var relu = conv.ReLU();
        var pool = relu.MaxPool2D();
        var output = pool.Plus(conv.AveragePool2D()).GlobalAveragePool2D().Dense(7);
        var plan = new VisionPlan(output, true, VisionLoss.CrossEntropy);
        Assert.AreEqual(5 * 7 * 6, pool.Elements);
        Assert.IsFalse(plan.Steps.Any(s => s.Fused));
        Assert.ThrowsExactly<ArgumentException>(() => pool.Plus(input));
        Assert.ThrowsExactly<ArgumentException>(() => input.Conv2D(4, groups: 2));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => input.Conv2D(1, 14));
    }

    /// <summary>Fusing an activation must not replace a normalization output used by a skip edge.</summary>
    [TestMethod]
    public void NormalizationFusionPreservesSharedOutputs()
    {
        var norm = VisionLayer.Input(3, 7, 5).BatchNorm();
        var output = norm.ReLU().Plus(norm).GlobalAveragePool2D();
        var plan = new VisionPlan(output, true, VisionLoss.CrossEntropy);
        Assert.IsFalse(plan.Steps.Any(s => s.Fused));
    }

    /// <summary>Checks grouped filter tiles, residual gradients, running statistics and exact tails
    /// against separate activation kernels. Avoid pooling and classification to keep reduction order identical.</summary>
    [TestMethod]
    [DataRow(4)]
    [DataRow(6)]
    [DataRow(8)]
    public void NormalizationActivationFusionMatchesSeparateKernels(int groups)
    {
        RequireDevice();
        var input = VisionLayer.Input(24, 9, 7);
        var x = input.Conv2D(24, padding: 1, groups: groups);
        var branch = x.BatchNorm().Swish().Conv2D(24, 1, groups: groups, bias: false).BatchNorm().ReLU();
        var output = branch.Plus(x).BatchNorm().Sigmoid().GlobalAveragePool2D();
        using var fused = new VisionTrainer(output, 5, VisionLoss.MeanSquaredError);
        using var separate = new VisionTrainer(output, 5, VisionLoss.MeanSquaredError, fuse: false);
        Assert.AreEqual(3, fused.FusedBlocks);
        foreach (var n in new[] { 5, 2, 5 })
        {
            var batch = new VisionBatch(Images(n * input.Elements), Images(n * output.Elements));
            var expected = separate.Train(batch, 0.003f);
            Assert.AreEqual(expected, fused.Train(batch, 0.003f));
            Assert.AreEqual(separate.Evaluate(batch), fused.Evaluate(batch));
        }
        using var a = new MemoryStream();
        using var b = new MemoryStream();
        fused.Save(a);
        separate.Save(b);
        CollectionAssert.AreEqual(b.ToArray(), a.ToArray());
        CheckOnnx(fused, Images(2 * input.Elements), 2, 24, 9, 7);
    }

    /// <summary>Checks graph replay, exact partial batches, fusion and a resumed dropout/Adam update.</summary>
    [TestMethod]
    public void FusedTrainingMatchesUnfusedAndResumes()
    {
        RequireDevice();
        var net = VisionLayer.Input(2, 9, 11).Conv2D(8, padding: 1).ReLU().MaxPool2D()
            .Conv2D(4, groups: 2).ReLU().MaxPool2D().Dropout(0.15f).Dense(3);
        using var trainer = new VisionTrainer(net, 4);
        using var reference = new VisionTrainer(net, 3, fuse: false);
        Assert.AreEqual(2, trainer.FusedBlocks);
        var batch = new VisionBatch(Images(3 * trainer.InputSize), new float[] { 0, 0, 1, 1, 0, 0, 0, 1, 0 });
        for (var i = 0; i < 5; ++i)
        {
            var a = trainer.Train(batch, 0.003f);
            var b = reference.Train(batch, 0.003f);
            Assert.AreEqual(a.Loss, b.Loss, 0.0001);
        }
        Assert.AreEqual(1, trainer.GraphCount);
        using var saved = new MemoryStream();
        trainer.Save(saved);
        trainer.Train(batch, 0.01f);
        saved.Position = 0;
        trainer.Restore(saved);
        Assert.AreEqual(reference.Train(batch, 0.002f).Loss, trainer.Train(batch, 0.002f).Loss, 0.0001);
        CheckOnnx(trainer, batch.Images.ToArray(), 3, 2, 9, 11);
        using var truncated = new MemoryStream(saved.ToArray()[..^1]);
        Assert.ThrowsExactly<EndOfStreamException>(() => trainer.Restore(truncated));
        Assert.AreEqual(6, trainer.Updates);
    }

    /// <summary>Tests masked multi-target fitting and inference on a non-square residual CNN.</summary>
    [TestMethod]
    public void MaskedRegressionFitsAndExports()
    {
        RequireDevice();
        var x = VisionLayer.Input(3, 8, 12).Conv2D(6, stride: 2, padding: 1, bias: false);
        var net = x.BatchNorm().Swish().Conv2D(6, 1).Plus(x).AveragePool2D()
            .GlobalAveragePool2D().Dense(4).ReLU().Dense(2);
        using var trainer = new VisionTrainer(net, 4, VisionLoss.MeanSquaredError);
        var images = Images(4 * trainer.InputSize);
        var batch = new VisionBatch(images, new float[] { 1, float.NaN, 1, 2, 1, 2, 1, 2 },
            new float[] { 1, 0, 1, 0.5f, 1, 1, 0, 0 });
        var before = trainer.Evaluate(batch);
        Assert.AreEqual(3, before.Samples);
        Assert.AreEqual(0, trainer.Train(batch with { Mask = new float[8] }, 0.01f).Samples);
        Assert.AreEqual(0, trainer.Updates);
        var best = trainer.Fit(150, _ => [batch], () => [batch], (_, _) => 0.03f);
        Assert.AreEqual(best.Epoch, trainer.Updates);
        Assert.IsTrue(best.Validation.Loss < before.Loss * 0.3, $"{before} -> {best}");
        Assert.AreEqual(best.Validation, trainer.Evaluate(batch));
        CheckOnnx(trainer, images, 4, 3, 8, 12);
    }

    /// <summary>Checks every warp receives the same channel statistics for spatial batch normalization.</summary>
    [TestMethod]
    public void BatchNormUsesAllSpatialPositions()
    {
        RequireDevice();
        var network = VisionLayer.Input(1, 8, 8).BatchNorm(1f).GlobalAveragePool2D();
        using var trainer = new VisionTrainer(network, 2, VisionLoss.MeanSquaredError);
        var images = new float[128];
        images.AsSpan(0, 64).Fill(2);
        images.AsSpan(64).Fill(6);
        var metrics = trainer.Train(new(images, new float[] { -1, 1 }), 0.001f);
        Assert.AreEqual(0, metrics.Loss, 1e-8);
        var predictions = new float[2];
        trainer.Predict(images, predictions);
        Assert.AreEqual(-1f, predictions[0], 0.002f);
        Assert.AreEqual(1f, predictions[1], 0.002f);
    }

    /// <summary>Checks split moments and affine gradients on nonuniform samples and an incomplete tile.</summary>
    [TestMethod]
    [DataRow(4, 1e-5f)]
    [DataRow(5, 0.1f)]
    public void SplitBatchNormMatchesCpu(int count, float epsilon)
    {
        RequireDevice();
        const int area = 61 * 71;
        const float rate = 0.05f;
        var network = VisionLayer.Input(1, 61, 71).BatchNorm(1f, epsilon).ReLU().GlobalAveragePool2D();
        using var trainer = new VisionTrainer(network, 5, new Sgd(), VisionLoss.MeanSquaredError);
        var images = new float[count * area];
        var targets = new float[count];
        for (var n = 0; n < count; ++n)
        {
            targets[n] = n * 0.21f;
            for (var i = 0; i < area; ++i)
            {
                images[n * area + i] = 64 + n * 0.25f + ((i + n * 5) % 37 - 18) * 0.03125f;
            }
        }
        var mean = images.Average(x => (double)x);
        var variance = images.Average(x => (x - mean) * (x - mean));
        var inverseStdDev = 1 / Math.Sqrt(variance + epsilon);
        var batch = new VisionBatch(images, targets);
        var predictions = new float[count];
        var loss = 0.0;
        var dGamma = 0.0;
        var dBeta = 0.0;
        for (var n = 0; n < count; ++n)
        {
            var (prediction, active) = PredictSample(n, 1, 0);
            var error = prediction - targets[n];
            loss += error * error / count;
            dGamma += 2 * error * prediction / count;
            dBeta += 2 * error * active / count;
        }

        using var checkpoint = new MemoryStream();
        trainer.Save(checkpoint);
        var metrics = trainer.Train(batch, rate);
        Assert.AreEqual(loss, metrics.Loss, 1e-5);
        trainer.Predict(images, predictions);
        for (var n = 0; n < count; ++n)
        {
            var (expected, _) = PredictSample(n, 1 - rate * dGamma, -rate * dBeta);
            Assert.AreEqual(expected, predictions[n], 1e-4);
        }

        checkpoint.Position = 0;
        trainer.Restore(checkpoint);
        Assert.AreEqual(metrics, trainer.Train(batch, rate));
        var replay = new float[count];
        trainer.Predict(images, replay);
        CollectionAssert.AreEqual(predictions, replay);

        (double Prediction, double Active) PredictSample(int n, double gamma, double beta)
        {
            double sum = 0;
            var active = 0;
            foreach (var x in images.AsSpan(n * area, area))
            {
                var z = (x - mean) * inverseStdDev * gamma + beta;
                if (z > 0)
                {
                    sum += z;
                    ++active;
                }
            }
            return (sum / area, (double)active / area);
        }
    }

    /// <summary>Near-constant channels use the same epsilon in CUDA, ONNX and resumed training.</summary>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void BatchNormEpsilonSurvivesExportAndRestore(bool scheduled)
    {
        RequireDevice();
        const float epsilon = 0.001f;
        var input = VisionLayer.Input(1, 1, 1);
        var model = input.BatchNorm(1f, epsilon);
        using var trainer = new VisionTrainer(model, 1, VisionLoss.MeanSquaredError);
        var parameters = new TrainingParameters(0.01f, Momentum: scheduled ? 0.8 : null);
        trainer.Train(new VisionBatch(new float[] { 1 }, new float[] { 0 }), parameters);
        float[] images = [1.01f];
        var output = new float[1];
        trainer.Predict(images, output);
        Assert.AreEqual((images[0] - 1) / MathF.Sqrt(epsilon), output[0], 1e-6f);
        CheckOnnx(trainer, images, 1, 1, 1, 1);

        using var state = new MemoryStream();
        trainer.Save(state);
        state.Position = 0;
        using var restored = new VisionTrainer(model, 1, VisionLoss.MeanSquaredError);
        restored.Restore(state);
        var expected = output[0];
        restored.Predict(images, output);
        Assert.AreEqual(expected, output[0]);

        var different = input.BatchNorm(1f, 0.01f);
        using var incompatible = new VisionTrainer(different, 1, VisionLoss.MeanSquaredError);
        state.Position = 0;
        Assert.ThrowsExactly<InvalidDataException>(() => incompatible.Restore(state));
    }

    /// <summary>Checks the residual adjoint, absolute error and AdamW against scalar CPU updates.</summary>
    [TestMethod]
    public void ResidualUpdatesMatchCpuReference()
    {
        RequireDevice();
        var input = VisionLayer.Input(1, 1, 1);
        var projection = input.Conv2D(1, 1, bias: false);
        var net = projection.Plus(projection.Sigmoid());
        using var trainer = new VisionTrainer(net, 2, VisionLoss.MeanAbsoluteError);
        var batch = new VisionBatch(new float[] { 2, -1 }, new float[] { -2, 1 });
        var random = new Random(42);
        double w = (2 * random.NextSingle() - 1) * MathF.Sqrt(6);
        double m = 0, v = 0;
        var prediction = new float[2];
        for (var step = 1; step <= 10; ++step)
        {
            double gradient = 0, loss = 0;
            for (var i = 0; i < 2; ++i)
            {
                var x = batch.Images.Span[i];
                var s = 1 / (1 + Math.Exp(-w * x));
                var d = w * x + s - batch.Targets.Span[i];
                gradient += 0.5 * Math.Sign(d) * x * (1 + s * (1 - s));
                loss += 0.5 * Math.Abs(d);
            }
            const float lr = 0.2f, decay = 0.01f;
            m += 0.1 * (gradient - m);
            v += 0.001 * (gradient * gradient - v);
            var direction = m / (1 - Math.Pow(0.9, step)) / (Math.Sqrt(v / (1 - Math.Pow(0.999, step))) + 1e-8);
            w -= lr * (direction + decay * w);
            var actual = trainer.Train(batch, lr, decay);
            Assert.AreEqual(loss, actual.Loss, 1e-5);
            trainer.Predict(batch.Images.Span, prediction);
            Assert.AreEqual(2 * w + 1 / (1 + Math.Exp(-2 * w)), prediction[0], 1e-5);
        }
    }

    /// <summary>Compares plain, momentum and Nesterov SGD to scalar updates with changing rates and L2 decay.</summary>
    [TestMethod]
    [DataRow(0f, false, false)]
    [DataRow(0.75f, false, false)]
    [DataRow(0.75f, true, false)]
    [DataRow(0.75f, false, true)]
    [DataRow(0.75f, true, true)]
    public void SgdMatchesCpuAfterRestore(float momentum, bool nesterov, bool scheduled)
    {
        RequireDevice();
        var model = VisionLayer.Input(1, 1, 1).Dense(1, bias: false);
        var optimizer = new Sgd(momentum, nesterov);
        using var trainer = new VisionTrainer(model, 1, optimizer, VisionLoss.MeanSquaredError);
        var images = new float[] { 1 };
        var prediction = new float[1];
        trainer.Predict(images, prediction);
        double weight = prediction[0], velocity = 0;
        const float decay = 0.05f;
        for (var step = 0; step < 6; ++step)
        {
            var rate = 0.1f / (1 + step);
            var target = step % 2 == 0 ? -0.25f : 0.5f;
            var batch = new VisionBatch(images, new[] { target });
            var gradient = 2 * (weight - target) + decay * weight;
            var scheduledMomentum = nesterov ? 0.9f - 0.1f * step : 0.1f * Math.Abs(step - 2);
            var coefficient = scheduled ? scheduledMomentum : momentum;
            velocity = coefficient * velocity + gradient;
            weight -= rate * (nesterov ? gradient + coefficient * velocity : velocity);
            if (step == 3)
            {
                using var saved = new MemoryStream();
                trainer.Save(saved);
                trainer.Train(batch, 0.5f);
                saved.Position = 0;
                trainer.Restore(saved);
            }
            trainer.Train(batch, new TrainingParameters(rate, decay, scheduled ? coefficient : null));
            trainer.Predict(images, prediction);
            Assert.AreEqual(weight, prediction[0], 1e-6);
        }
        Assert.AreEqual(6, trainer.Updates);
    }

    /// <summary>Changing beta1 must correct by the product of the actual decays, including after restore.</summary>
    [TestMethod]
    public void ScheduledAdamWMatchesCpuAcrossFixedAndVariableMomentum()
    {
        RequireDevice();
        var model = VisionLayer.Input(1, 1, 1).Dense(1, bias: false);
        using var trainer = new VisionTrainer(model, 1, new AdamW(0.7, 0.95, 0.05f), VisionLoss.MeanSquaredError);
        var images = new float[] { 1 };
        var prediction = new float[1];
        trainer.Predict(images, prediction);
        double weight = prediction[0], m = 0, v = 0, product = 1;
        double?[] momenta = [null, null, 0.9, 0.4, null, 0.8];
        for (var i = 0; i < momenta.Length; ++i)
        {
            var beta1 = momenta[i] ?? 0.7;
            var target = i % 2 == 0 ? -0.5f : 0.25f;
            var gradient = 2 * (weight - target);
            product *= beta1;
            m = beta1 * m + (1 - beta1) * gradient;
            v = 0.95 * v + 0.05 * gradient * gradient;
            var direction = m / (1 - product) / (Math.Sqrt(v / (1 - Math.Pow(0.95, i + 1))) + 0.05);
            var p = new TrainingParameters(0.1f / (1 + i), 0.02f * i, momenta[i]);
            weight -= p.LearningRate * (direction + p.WeightDecay * weight);
            var batch = new VisionBatch(images, new[] { target });
            if (i == 2 || i == 4)
            {
                using var saved = new MemoryStream();
                trainer.Save(saved);
                trainer.Train(batch, new TrainingParameters(0.5f, Momentum: 0.1));
                saved.Position = 0;
                trainer.Restore(saved);
            }
            trainer.Train(batch, p);
            trainer.Predict(images, prediction);
            Assert.AreEqual(weight, prediction[0], 1e-6);
        }
        Assert.AreEqual(2, trainer.GraphCount);
    }

    /// <summary>Checks non-default AdamW bias corrections, decoupled decay and checkpoint configuration matching.</summary>
    [TestMethod]
    public void CustomAdamWMatchesCpuAndRejectsMismatchedState()
    {
        RequireDevice();
        var model = VisionLayer.Input(1, 1, 1).Dense(1, bias: false);
        var optimizer = new AdamW(beta1: 0.7, beta2: 0.95, epsilon: 0.05f);
        using var trainer = new VisionTrainer(model, 1, optimizer, VisionLoss.MeanSquaredError);
        var images = new float[] { 1 };
        var prediction = new float[1];
        trainer.Predict(images, prediction);
        double weight = prediction[0], m = 0, v = 0;
        for (var step = 1; step <= 6; ++step)
        {
            var target = step % 2 == 0 ? 0.25f : -0.5f;
            var gradient = 2 * (weight - target);
            m = 0.7 * m + 0.3 * gradient;
            v = 0.95 * v + 0.05 * gradient * gradient;
            var direction = m / (1 - Math.Pow(0.7, step)) / (Math.Sqrt(v / (1 - Math.Pow(0.95, step))) + 0.05);
            weight -= 0.1 * (direction + 0.2 * weight);
            trainer.Train(new(images, new[] { target }), 0.1f, 0.2f);
            trainer.Predict(images, prediction);
            Assert.AreEqual(weight, prediction[0], 1e-6);
        }
        using var saved = new MemoryStream();
        trainer.Save(saved);
        using var other = new VisionTrainer(model, 1, new AdamW(0.7, 0.95, 0.01f), VisionLoss.MeanSquaredError);
        other.Predict(images, prediction);
        var before = prediction[0];
        saved.Position = 0;
        Assert.ThrowsExactly<InvalidDataException>(() => other.Restore(saved));
        other.Predict(images, prediction);
        Assert.AreEqual(before, prediction[0]);
        Assert.AreEqual(0, other.Updates);
    }

    /// <summary>Checks bit packing, interleaved channel order, double-buffer reuse and tail weighting.</summary>
    [TestMethod]
    [DataRow(ImageFormat.Bit1, VisionPrecision.Float32)]
    [DataRow(ImageFormat.Planar8, VisionPrecision.Float32)]
    [DataRow(ImageFormat.Bgr24, VisionPrecision.Float32)]
    [DataRow(ImageFormat.Bgr24, VisionPrecision.BFloat16)]
    [DataRow(ImageFormat.Bgr24, VisionPrecision.Float16)]
    public void StreamedImagesMatchFloatTraining(ImageFormat format, VisionPrecision precision)
    {
        RequireDevice();
        if (precision != VisionPrecision.Float32)
        {
            cuDeviceGet(out var device, 0).Ok();
            if (device.GetArchitecture() < 80)
            {
                Assert.Inconclusive("Tensor Core training requires compute capability 8.0 or later.");
            }
        }
        const int pixels = 3 * 5;
        const int size = 3 * pixels;
        const int samples = 11;
        const int capacity = 3;
        var outputs = precision == VisionPrecision.Float32 ? 4 : 17;
        var stride = format == ImageFormat.Bit1 ? (size + 7) / 8 : size;
        var bytes = new byte[samples * stride];
        new Random(71).NextBytes(bytes);
        var images = new float[samples * size];
        var targets = new float[samples * outputs];
        for (var n = 0; n < samples; ++n)
        {
            targets[n * outputs + n % outputs] = 1;
            for (var i = 0; i < size; ++i)
            {
                var offset = n * stride;
                images[n * size + i] = format switch
                {
                    ImageFormat.Bit1 => (bytes[offset + i / 8] >> (i % 8)) & 1,
                    ImageFormat.Bgr24 => bytes[offset + i % pixels * 3 + i / pixels] * (1f / 255),
                    _ => bytes[offset + i] * (1f / 255)
                };
            }
        }
        var net = VisionLayer.Input(3, 3, 5).Dense(outputs);
        using var streamed = new VisionTrainer(net, capacity, precision: precision);
        using var reference = new VisionTrainer(net, capacity, precision: precision);
        streamed.PrepareImages(format, samples % capacity);
        var metrics = streamed.TrainImages(Batches(), format, Rate);
        double loss = 0;
        for (var i = 0; i < samples; i += capacity)
        {
            var count = Math.Min(capacity, samples - i);
            var batch = new VisionBatch(images.AsMemory(i * size, count * size),
                targets.AsMemory(i * outputs, count * outputs));
            loss += reference.Train(batch, Rate(reference.Updates)).Loss * count;
        }
        Assert.AreEqual(samples, metrics.Samples);
        Assert.AreEqual(loss / samples, metrics.Loss, 1e-5);
        var evaluation = streamed.EvaluateImages(Batches(), format);
        Assert.AreEqual(samples, evaluation.Samples);
        Assert.AreEqual(4, streamed.Updates);
        var actual = new float[samples * outputs];
        var expected = new float[actual.Length];
        streamed.PredictImages(bytes, format, actual);
        for (var i = 0; i < samples; i += capacity)
        {
            var count = Math.Min(capacity, samples - i);
            reference.Predict(images.AsSpan(i * size, count * size), expected.AsSpan(i * outputs, count * outputs));
        }
        for (var i = 0; i < actual.Length; ++i)
        {
            Assert.AreEqual(expected[i], actual[i], 1e-5f);
        }

        static float Rate(int step) => 0.002f * (step + 1);

        IEnumerable<ImageBatch> Batches()
        {
            var buffer = new byte[stride * capacity];
            var labels = new int[capacity];
            for (var i = 0; i < samples; i += capacity)
            {
                var count = Math.Min(capacity, samples - i);
                bytes.AsSpan(i * stride, count * stride).CopyTo(buffer);
                for (var j = 0; j < count; ++j)
                {
                    labels[j] = (i + j) % outputs;
                }
                yield return new(buffer.AsMemory(0, count * stride), labels.AsMemory(0, count));
            }
        }
    }

    /// <summary>Checks that indexed pinned writes have the same shuffle, tail and updates as managed batches.</summary>
    [TestMethod]
    public void IndexedEpochMatchesManagedStream()
    {
        RequireDevice();
        const int samples = 11, capacity = 4, seed = 19;
        var bytes = new byte[samples * 3 * 5];
        new Random(17).NextBytes(bytes);
        var labels = Enumerable.Range(0, samples).Select(i => i % 3).ToArray();
        var batch = new ImageBatch(bytes, labels).PackBits();
        var data = ImageDataset.FromMemory(batch, ImageFormat.Bit1, 1, 3, 5);
        var model = VisionLayer.Input(1, 3, 5).Dense(3);
        using var indexed = new VisionTrainer(model, capacity);
        using var streamed = new VisionTrainer(model, capacity);
        var transposed = ImageDataset.FromMemory(batch, ImageFormat.Bit1, 1, 5, 3);
        Assert.ThrowsExactly<ArgumentException>(() => new ImageTraining(indexed, transposed));
        var order = new List<int>(samples);
        var tracked = new ImageDataset(samples, ImageFormat.Bit1, 1, 3, 5, (indices, images, targets, random) =>
        {
            order.AddRange(indices.Span);
            data.ReadBatch(indices, images, targets, random);
        });
        var training = new ImageTraining(indexed, tracked, seed);
        var first = Enumerable.Range(0, samples).ToArray();
        new Random(seed).Shuffle(first);
        var rate = training.WarmupCosine(3, 0.01f);
        for (var i = 0; i < 3; ++i)
        {
            order.Clear();
            var actual = training.TrainEpoch(rate);
            CollectionAssert.AreEquivalent(first, order);
            Assert.AreEqual(i == 0, order.SequenceEqual(first));
            var expected = streamed.TrainImages(Batches(), ImageFormat.Bit1, rate);
            Assert.AreEqual(expected, actual);
        }
        Assert.AreEqual(9, indexed.Updates);
        order.Sort();
        Assert.AreEqual(streamed.EvaluateImages(Batches(), ImageFormat.Bit1), indexed.EvaluateImages(data));

        IEnumerable<ImageBatch> Batches()
        {
            foreach (var indices in order.Chunk(capacity))
            {
                var images = indices.SelectMany(i => batch.Images.Slice(2 * i, 2).ToArray()).ToArray();
                yield return new(images, indices.Select(i => labels[i]).ToArray());
            }
        }
    }

    /// <summary>Checks per-image reflection and flipping on a non-square input, including an unaligned bit tail.</summary>
    [TestMethod]
    [DataRow(ImageFormat.Bit1)]
    [DataRow(ImageFormat.Planar8)]
    [DataRow(ImageFormat.Bgr24)]
    public void FusedAugmentationMatchesExplicitPixels(ImageFormat format)
    {
        RequireDevice();
        const int width = 5, height = 3, area = width * height, samples = 3;
        var channels = format == ImageFormat.Bit1 ? 1 : 3;
        var bytes = new byte[samples * channels * area];
        new Random(71).NextBytes(bytes);
        var expected = new byte[bytes.Length];
        ImageAugmentation.Transform[] transforms = [new(-2, 1, 1), new(1, -2, 0), new(0, 0, 1)];
        for (var i = 0; i < expected.Length; ++i)
        {
            var n = i / (channels * area);
            var (dx, dy, flip) = transforms[n];
            var x = i % width;
            var y = i / width % height;
            var c = i / area % channels;
            var row = Reflect(y + dy, height);
            var column = Reflect((flip == 0 ? x : width - 1 - x) + dx, width);
            var pixel = row * width + column;
            var offset = format == ImageFormat.Bgr24 ? pixel * channels + c : c * area + pixel;
            expected[i] = bytes[n * channels * area + offset];
        }
        var labels = new[] { 2, 1, 0 };
        var source = new ImageBatch(bytes, labels);
        var reference = new ImageBatch(expected, labels);
        if (format == ImageFormat.Bit1)
        {
            source = source.PackBits();
            reference = reference.PackBits();
        }
        var data = ImageDataset.FromMemory(source, format, channels, height, width);
        var model = Dense(3);
        using var device = model.Compile(data, 2);
        using var explicitPixels = model.Compile(data, 2);
        var start = 0;
        var actual = device.RunDataset(data, new[] { 0, 1, 2 }, null, (_, _) => new(0.01f), default, batch =>
        {
            transforms.AsSpan(start, batch.Length).CopyTo(batch);
            start += batch.Length;
        });
        var layout = format == ImageFormat.Bgr24 ? ImageFormat.Planar8 : format;
        var metrics = explicitPixels.TrainImages([reference.Slice(0, 2), reference.Slice(2, 1)], layout, _ => 0.01f);
        Assert.AreEqual(metrics, actual);
        Assert.AreEqual(explicitPixels.EvaluateImages(data), device.EvaluateImages(data));

        static int Reflect(int x, int size) => size - 1 - Math.Abs(Math.Abs(x) - (size - 1));
    }

    /// <summary>Cancellation during a read cannot enqueue stale bytes or leave the previous slot pending.</summary>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void CancelledReadCanResumeWithCleanSlots(bool grouped)
    {
        RequireDevice();
        using var trainer = new VisionTrainer(VisionLayer.Input(1, 1, 1).Dense(2), 2);
        using var cancellation = new CancellationTokenSource();
        var reads = 0;
        var disposed = 0;
        var data = grouped
            ? new ImageDataset(5, ImageFormat.Planar8, 1, 1, 1, [3, 2], order =>
                new TestStream(order, Read, () => ++disposed))
            : new ImageDataset(5, ImageFormat.Planar8, 1, 1, 1, Read);
        var training = new ImageTraining(trainer, data);
        Assert.ThrowsExactly<OperationCanceledException>(() =>
            training.TrainEpoch(_ => 0.01f, cancellationToken: cancellation.Token));
        Assert.AreEqual(1, trainer.Updates);
        Assert.AreEqual(grouped ? 1 : 0, disposed);
        Assert.AreEqual(5, training.TrainEpoch(_ => 0.01f).Samples);
        Assert.AreEqual(4, trainer.Updates);
        Assert.AreEqual(grouped ? 2 : 0, disposed);

        void Read(ReadOnlyMemory<int> indices, Span<byte> pixels, Span<int> labels, Random? random)
        {
            pixels.Fill(127);
            labels.Clear();
            if (++reads == 2)
            {
                cancellation.Cancel();
            }
        }
    }

    sealed class TestStream(ReadOnlyMemory<int> order, ImageBatchReader read, Action dispose) : IImageBatchStream
    {
        int _offset;

        public void ReadBatch(Span<byte> images, Span<int> labels, Random? random)
        {
            read(order.Slice(_offset, labels.Length), images, labels, random);
            _offset += labels.Length;
        }

        public void Dispose() => dispose();
    }

    /// <summary>Opposing train and validation labels force the best checkpoint to precede the last epoch.</summary>
    [TestMethod]
    public void ImageFitRestoresBestUpdateAndRestartsSchedule()
    {
        RequireDevice();
        using var trainer = new VisionTrainer(VisionLayer.Input(1, 1, 1).Dense(2), 2);
        var training = new ImageTraining(trainer, Split(0));
        var validation = Split(1);
        var history = new List<VisionEpoch>();
        var best = training.Fit(3, validation, _ => 0.1f, progress: history.Add);
        Assert.HasCount(3, history);
        Assert.IsTrue(history[2].Validation.Loss > history[0].Validation.Loss);
        Assert.AreEqual(history[0], best);
        Assert.AreEqual(2, trainer.Updates);
        Assert.AreEqual(best.Validation, trainer.EvaluateImages(validation));
        var schedule = training.WarmupCosine(2, 0.1f);
        Assert.AreEqual(0.01f, schedule(trainer.Updates), 1e-7f);
        Assert.AreEqual(0.001f, schedule(trainer.Updates + 3), 1e-7f);
        Assert.AreEqual(0.001f, schedule(trainer.Updates + 8), 1e-7f);

        static ImageDataset Split(int label) => new(3, ImageFormat.Planar8, 1, 1, 1, (_, pixels, labels, random) =>
        {
            Assert.AreEqual(label == 0, random != null);
            pixels.Clear();
            labels.Fill(label);
        });
    }

    /// <summary>Replays augmentation, shuffle, dropout, normalization and optimizer state across a restart.</summary>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void DeterministicFitIsBitwiseReproducibleAcrossEpochCheckpoints(bool oneCycle)
    {
        RequireDevice();
        var train = new ImageDataset(13, ImageFormat.Bgr24, 3, 8, 8, Read);
        var model = Sequential(Conv2D(8, padding: 1), ReLU(), MaxPool2D(), BatchNorm(),
            Conv2D(8, padding: 1), ReLU(), MaxPool2D(), Dropout(0.25f), Dense(100));
        var rate = LearningRates.WarmupCosine(0.01f, updates: 12);
        var cycle = TrainingSchedules.OneCycle(0.01f, updates: 12);
        ImageFitOptions Options(int epochs)
        {
            var fit = oneCycle ? new ImageFitOptions(epochs, cycle) : new ImageFitOptions(epochs, rate);
            return fit with { Augmentation = new(2, horizontalFlip: true) };
        }
        var options = Options(3);
        using var continuous = model.Compile(train, 4, seed: 17);
        var expected = new List<VisionEpoch>();
        continuous.FitImages(train, options, progress: expected.Add);
        var state = Save(continuous);

        using var replay = model.Compile(train, 4, seed: 17);
        var actual = new List<VisionEpoch>();
        replay.FitImages(train, options, progress: actual.Add);
        CollectionAssert.AreEqual(expected, actual);
        CollectionAssert.AreEqual(state, Save(replay));

        using var first = model.Compile(train, 4, seed: 17);
        first.FitImages(train, Options(1));
        using var checkpoint = new MemoryStream(Save(first));
        using var resumed = model.Compile(train, 4, seed: 99);
        var training = new ImageTraining(resumed, train);
        resumed.Restore(checkpoint);
        var last = training.Fit(Options(2));
        Assert.AreEqual(expected[^1].Training, last.Training);
        CollectionAssert.AreEqual(state, Save(resumed));

        static byte[] Save(VisionTrainer trainer)
        {
            using var stream = new MemoryStream();
            trainer.Save(stream);
            return stream.ToArray();
        }

        static void Read(ReadOnlyMemory<int> indices, Span<byte> images, Span<int> labels, Random? random)
        {
            random!.NextBytes(images);
            indices.Span.CopyTo(labels);
        }
    }

    /// <summary>Reader draws cannot perturb shuffle or device augmentation, even across separate fit calls.</summary>
    [TestMethod]
    public void ReaderRandomnessIsIndependentOfShuffleAndDeviceTransforms()
    {
        RequireDevice();
        var pixels = new byte[11 * 3 * 4];
        new Random(31).NextBytes(pixels);
        var batch = new ImageBatch(pixels, Enumerable.Range(0, 11).Select(i => i % 3).ToArray());
        var train = ImageDataset.FromMemory(batch, ImageFormat.Planar8, 1, 3, 4);
        var noisy = new ImageDataset(11, ImageFormat.Planar8, 1, 3, 4, (indices, images, labels, random) =>
        {
            random!.Next();
            train.ReadBatch(indices, images, labels, random);
        });
        var model = Dense(3);
        using var reference = model.Compile(train, 4, seed: 51);
        using var replay = model.Compile(train, 4, seed: 51);
        var expected = reference.FitImages(train, Options(2));
        replay.FitImages(noisy, Options(1));
        var actual = replay.FitImages(noisy, Options(1));
        Assert.AreEqual(expected.Training, actual.Training);
        Assert.AreEqual(reference.EvaluateImages(train), replay.EvaluateImages(train));

        static ImageFitOptions Options(int epochs) => new(epochs, _ => 0.01f) { Augmentation = new(1, horizontalFlip: true) };
    }

    /// <summary>Training without validation matches a manual epoch loop, including tail updates and weight decay.</summary>
    [TestMethod]
    public void FitWithoutValidationKeepsLastEpoch()
    {
        RequireDevice();
        var batch = new ImageBatch(new byte[] { 127, 1, 249, 32, 69 }, new[] { 0, 0, 1, 0, 1 });
        var data = ImageDataset.FromMemory(batch, ImageFormat.Planar8, 1, 1, 1);
        var model = Dense(2);
        using var trainer = model.Compile(data, 2);
        using var reference = model.Compile(data, 2);
        var options = new ImageFitOptions(epochs: 3, peakRate: 0.02f) { WeightDecay = 0.1f };
        Assert.ThrowsExactly<ArgumentException>(() => trainer.FitImages(data, options with { Patience = 1 }));
        Assert.ThrowsExactly<ArgumentException>(() => trainer.FitImages(data, options with { Augmentation = new(1) }));
        Assert.AreEqual(0, trainer.Updates);
        var history = new List<VisionEpoch>();
        var last = trainer.FitImages(data, options, progress: history.Add);
        Assert.HasCount(3, history);
        Assert.AreEqual(history[^1], last);
        Assert.AreEqual(9, trainer.Updates);
        var training = new ImageTraining(reference, data);
        var rate = training.WarmupCosine(3, 0.02f);
        foreach (var epoch in history)
        {
            Assert.IsFalse(epoch.HasValidation);
            Assert.AreEqual(training.TrainEpoch(rate, 0.1f), epoch.Training);
        }
        Assert.AreEqual(reference.EvaluateImages(data), trainer.EvaluateImages(data));
    }

    /// <summary>Feedback stays paired with indices and labels across both slots, repeats, short
    /// batches and validation. The next epoch can shrink in response to the recorded errors.</summary>
    [TestMethod]
    public void AdaptiveSubsetsReportPerDrawResultsAndActualSchedulePosition()
    {
        RequireDevice();
        int[] labels = [0, 1, 0, 1, 0, 1, 0, 1, 0];
        var data = ImageDataset.FromMemory(new(new byte[labels.Length], labels), ImageFormat.Planar8, 1, 1, 1);
        using var trainer = Dense(2).Compile(data, 2);
        var training = new ImageTraining(trainer, data);
        var batches = new List<BatchContext>();
        var updates = new List<int>();
        var rates = new List<float>();
        var history = new List<ImageSample[]>();
        var options = new ImageFitOptions(2, 0.01f)
        {
            Sampler = (e, _, previous, order) =>
            {
                if (e.Epoch == 1)
                {
                    Assert.IsTrue(previous.IsEmpty);
                    new int[] { 8, 1, 4, 3, 1, 6, 2 }.CopyTo(order);
                    return 7;
                }
                Assert.IsTrue(e.Previous!.Value.HasValidation);
                CollectionAssert.AreEqual(history[0], previous.ToArray());
                var hardest = previous.ToArray().MaxBy(s => s.Loss);
                order[..3].Fill(hardest.Index);
                return 3;
            },
            TuneEpoch = (e, settings) =>
            {
                updates.Add(e.UpdatesPerEpoch);
                return settings;
            },
            TuneBatch = (_, p) =>
            {
                rates.Add(p.LearningRate);
                return p;
            },
            BatchCompleted = (batch, results) =>
            {
                batches.Add(batch);
                Assert.AreEqual(batch.Samples, results.Length);
                Assert.AreEqual((batch.Batch - 1) * 2 + results.Length, training.Samples.Length);
                foreach (var result in results)
                {
                    Assert.AreEqual(labels[result.Index], result.Label);
                }
            }
        };
        training.Fit(options, data, epoch =>
        {
            var draws = training.Samples.ToArray();
            history.Add(draws);
            Check(draws, epoch.Training);
            Assert.AreEqual(data.Count, epoch.Validation.Samples);
        });
        CollectionAssert.AreEqual(new[] { 8, 1, 4, 3, 1, 6, 2 }, history[0].Select(r => r.Index).ToArray());
        Assert.IsTrue(history[1].All(s => s.Index == history[0].MaxBy(r => r.Loss).Index));
        CollectionAssert.AreEqual(new[] { 4, 2 }, updates);
        CollectionAssert.AreEqual(new[] { 0, 1, 2, 3, 4, 5 }, batches.Select(b => b.Update).ToArray());
        Assert.AreEqual(new BatchContext(2, 2, 2, 1, 5), batches[^1]);
        Assert.AreEqual(0.001f, rates[0], 1e-8f);
        Assert.AreEqual(0.0001f, rates[^1], 1e-8f);
        var evaluation = new ImageSample[data.Count];
        var before = trainer.Updates;
        var score = trainer.EvaluateSamples(data, evaluation);
        Check(evaluation, score);
        Assert.AreEqual(before, trainer.Updates);
        Assert.AreEqual(trainer.EvaluateImages(data), score);
        CollectionAssert.AreEqual(Enumerable.Range(0, data.Count).ToArray(), evaluation.Select(s => s.Index).ToArray());
        CollectionAssert.AreEqual(history[^1], training.Samples.ToArray());

        static void Check(ImageSample[] draws, VisionMetrics metrics)
        {
            Assert.AreEqual(metrics.Samples, draws.Length);
            Assert.AreEqual(metrics.Loss, draws.Average(s => (double)s.Loss), 1e-12);
            Assert.AreEqual(metrics.Error, (double)draws.Count(s => s.Misclassified) / draws.Length);
        }
    }

    /// <summary>Reject invalid samples before opening a stream or submitting a GPU update.</summary>
    [TestMethod]
    public void RejectsInvalidSamplerOutputBeforeOpeningStream()
    {
        RequireDevice();
        var data = new ImageDataset(4, ImageFormat.Planar8, 1, 1, 1, [2, 2], _ => throw new InvalidOperationException());
        using var trainer = Dense(2).Compile(data, 2);
        var options = new ImageFitOptions(1, 0.01f);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            trainer.FitImages(data, options with { Sampler = (_, _, _, _) => 0 }));
        Assert.ThrowsExactly<ArgumentException>(() => trainer.FitImages(data, options with
        {
            Sampler = (_, _, _, order) =>
            {
                order[0] = data.Count;
                return 1;
            }
        }));
        Assert.AreEqual(0, trainer.Updates);
    }

    /// <summary>Epoch tuning sees the prior validation result. Per-batch changes do not leak into
    /// other updates, and selecting an earlier epoch rewinds the AdamW correction.</summary>
    [TestMethod]
    public void EpochAndBatchPoliciesComposeBeforeGraphReplay()
    {
        RequireDevice();
        var data = Split(0);
        using var trainer = Dense(2).Compile(data, 2);
        var training = new ImageTraining(trainer, data);
        training.TrainEpoch(_ => 0.01f);
        var cycle = training.OneCycle(3, 0.1f, weightDecay: 0.01f);
        var history = new List<VisionEpoch>();
        var batches = new List<BatchContext>();
        using var expected = new MemoryStream();
        var options = new ImageFitOptions(3, cycle)
        {
            TuneEpoch = (epoch, settings) =>
            {
                Assert.AreEqual(history.Count + 1, epoch.Epoch);
                Assert.AreEqual(epoch.Epoch * 2, epoch.Update);
                Assert.AreEqual(2, epoch.UpdatesPerEpoch);
                Assert.AreEqual(history.Count == 0 ? null : history[^1], epoch.Previous);
                if (epoch.Epoch == 2 && epoch.Previous is { HasValidation: true })
                {
                    return settings with { Schedule = _ => new(0.05f, 0.02f, 0.8), Augmentation = new(0, true) };
                }
                Assert.AreEqual(epoch.Epoch == 3, settings.Augmentation.HorizontalFlip);
                return settings;
            },
            TuneBatch = (batch, parameters) =>
            {
                batches.Add(batch);
                var baseline = batch.Epoch == 1 ? cycle(batch.Update) : new TrainingParameters(0.05f, 0.02f, 0.8);
                Assert.AreEqual(baseline, parameters);
                return parameters with { WeightDecay = 0.001f * batch.Update, Momentum = 0.9 - 0.01 * batch.Update };
            }
        };
        var best = training.Fit(options, Split(1), epoch =>
        {
            history.Add(epoch);
            if (epoch.Epoch == 1)
            {
                trainer.Save(expected);
            }
        });
        Assert.AreEqual(1, best.Epoch);
        Assert.AreEqual(4, trainer.Updates);
        CollectionAssert.AreEqual(new BatchContext[]
        {
            new(1, 1, 2, 2, 2), new(1, 2, 2, 1, 3),
            new(2, 1, 2, 2, 4), new(2, 2, 2, 1, 5),
            new(3, 1, 2, 2, 6), new(3, 2, 2, 1, 7)
        }, batches);
        using var actual = new MemoryStream();
        trainer.Save(actual);
        CollectionAssert.AreEqual(expected.ToArray(), actual.ToArray());

        using var reference = Dense(2).Compile(data, 2);
        var manual = new ImageTraining(reference, data);
        manual.TrainEpoch(_ => 0.01f);
        manual.TrainEpoch(i => cycle(i) with { WeightDecay = 0.001f * i, Momentum = 0.9 - 0.01 * i });
        using var tuned = new MemoryStream();
        reference.Save(tuned);
        CollectionAssert.AreEqual(tuned.ToArray(), actual.ToArray());

        static ImageDataset Split(int label) => new(3, ImageFormat.Planar8, 1, 1, 1, (_, pixels, labels, _) =>
        {
            pixels.Clear();
            labels.Fill(label);
        });
    }

    /// <summary>A rejected or cancelled update must not advance AdamW state, including when a slot is pending.</summary>
    [TestMethod]
    public void BatchPolicyFailuresLeaveUnsubmittedUpdatesUntouched()
    {
        RequireDevice();
        var reads = 0;
        var data = new ImageDataset(4, ImageFormat.Planar8, 1, 1, 1, (_, pixels, labels, _) =>
        {
            ++reads;
            pixels.Clear();
            labels.Clear();
        });
        using var trainer = Dense(2).Compile(data, 2);
        var training = new ImageTraining(trainer, data);
        var graphs = trainer.GraphCount;
        var options = new ImageFitOptions(1, training.OneCycle(1, 0.1f));
        using var cancellation = new CancellationTokenSource();
        Assert.ThrowsExactly<OperationCanceledException>(() => training.Fit(options with
        {
            TuneBatch = (batch, p) =>
            {
                if (batch.Batch == 2)
                {
                    cancellation.Cancel();
                }
                return p;
            }
        }, cancellationToken: cancellation.Token));
        using var before = new MemoryStream();
        trainer.Save(before);
        foreach (var invalid in new TrainingParameters[] { new(0), new(0.1f, -1), new(0.1f, 0, double.NaN) })
        {
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
                training.Fit(options with { TuneBatch = (_, _) => invalid }));
        }
        Assert.AreEqual(1, reads);
        Assert.AreEqual(1, trainer.Updates);
        Assert.AreEqual(graphs, trainer.GraphCount);
        using var after = new MemoryStream();
        trainer.Save(after);
        CollectionAssert.AreEqual(before.ToArray(), after.ToArray());
    }

    /// <summary>Early stopping restores all state, including SGD velocity, running statistics and schedule position.</summary>
    [TestMethod]
    public void PatienceRestoresBestStateAndAbsoluteSchedule()
    {
        RequireDevice();
        var train = Split(0);
        var validation = Split(1);
        var model = Sequential(BatchNorm(), Dense(2));
        using var trainer = model.Compile(train, 2, new Sgd(0.8f));
        var updates = new List<int>();
        var rate = LearningRates.Piecewise(0.1f, (2, 0.05f));
        var options = new ImageFitOptions(10, Schedule) { Patience = 2 };
        using var expected = new MemoryStream();
        var epochs = new List<int>();
        var best = trainer.FitImages(train, options, validation, epoch =>
        {
            epochs.Add(epoch.Epoch);
            if (epoch.Epoch == 1)
            {
                trainer.Save(expected);
            }
        });
        Assert.AreEqual(1, best.Epoch);
        CollectionAssert.AreEqual(new[] { 1, 2, 3 }, epochs);
        using var actual = new MemoryStream();
        trainer.Save(actual);
        CollectionAssert.AreEqual(expected.ToArray(), actual.ToArray());
        trainer.FitImages(train, validation, epochs: 1, learningRate: Schedule);
        CollectionAssert.AreEqual(new[] { 0, 1, 2, 3, 4, 5, 2, 3 }, updates);

        float Schedule(int update)
        {
            updates.Add(update);
            return rate(update);
        }

        static ImageDataset Split(int label) => new(4, ImageFormat.Planar8, 1, 1, 1, (_, pixels, labels, _) =>
        {
            pixels.Clear();
            labels.Fill(label);
        });
    }

    /// <summary>Checks wide sparse loss, first-maximum tie breaking and updates against dense targets.</summary>
    [TestMethod]
    [DataRow(33)]
    [DataRow(1000)]
    public void WideSparseObjectiveMatchesDense(int classes)
    {
        RequireDevice();
        const int count = 11;
        var net = VisionLayer.Input(1, 3, 7).Dense(classes);
        using var sparse = new VisionTrainer(net, count);
        using var dense = new VisionTrainer(net, count);
        var bytes = new byte[count * sparse.InputSize];
        new Random(17).NextBytes(bytes.AsSpan(sparse.InputSize));
        var images = Array.ConvertAll(bytes, x => x * (1f / 255));
        var targets = new float[count * classes];
        var labels = new int[count];
        for (var i = 0; i < count; ++i)
        {
            labels[i] = i == 0 ? 0 : classes - i;
            targets[i * classes + labels[i]] = 1;
        }
        ImageBatch[] batches = [new(bytes, labels)];
        var a = sparse.TrainImages(batches, ImageFormat.Planar8, _ => 0.001f);
        var b = dense.Train(new(images, targets), 0.001f);
        Assert.AreEqual(b.Loss, a.Loss, 1e-5);
        Assert.AreEqual(b.Error, a.Error);
        var actual = new float[targets.Length];
        var expected = new float[targets.Length];
        sparse.Predict(images, actual);
        dense.Predict(images, expected);
        for (var i = 0; i < actual.Length; ++i)
        {
            Assert.AreEqual(expected[i], actual[i], 1e-6f);
        }
    }

    /// <summary>Exercises a larger BGR image and a classification head wider than one warp.</summary>
    [TestMethod]
    [DataRow(1)]
    [DataRow(2)]
    public void SmallImageClassificationWithGroupedResidual(int stride)
    {
        RequireDevice();
        var stem = VisionLayer.Input(3, 64, 64).Conv2D(16, stride: stride, padding: 1).ReLU().MaxPool2D();
        var block = stem.Conv2D(16, padding: 1, groups: 16).ReLU().Conv2D(16, 1).Plus(stem);
        var net = block.Conv2D(32, stride: 2, padding: 1).ReLU().GlobalAveragePool2D().Dense(200);
        using var trainer = new VisionTrainer(net, 4);
        var bytes = new byte[4 * trainer.InputSize];
        new Random(10).NextBytes(bytes);
        ImageBatch[] batches = [new(bytes, new[] { 0, 199, 101, 40 })];
        var before = trainer.TrainImages(batches, ImageFormat.Bgr24, _ => 0.001f);
        var after = trainer.EvaluateImages(batches, ImageFormat.Bgr24);
        Assert.IsTrue(after.Loss < before.Loss);
        CheckOnnx(trainer, Images(bytes.Length), 4, 3, 64, 64);
    }

    static void CheckOnnx(VisionTrainer trainer, float[] images, int n, int c, int h, int w)
    {
        using var stream = new MemoryStream();
        trainer.ExportOnnx(stream);
        using var session = new InferenceSession(stream.ToArray());
        var tensor = new DenseTensor<float>(images, [n, c, h, w]);
        using var results = session.Run([NamedOnnxValue.CreateFromTensor("images", tensor)]);
        var expected = results.Single().AsTensor<float>().ToArray();
        var actual = new float[n * trainer.OutputSize];
        trainer.Predict(images, actual);
        for (var i = 0; i < actual.Length; i++)
        {
            Assert.AreEqual(expected[i], actual[i], 0.0001f);
        }
    }

    static float[] Images(int size)
    {
        var random = new Random(123);
        return Enumerable.Range(0, size).Select(_ => random.NextSingle()).ToArray();
    }

    static void RequireDevice()
    {
        try
        {
            var result = CuInit.TryEnsureInit();
            if (result is CUresult.CUDA_ERROR_NO_DEVICE or CUresult.CUDA_ERROR_SYSTEM_DRIVER_MISMATCH)
            {
                Assert.Inconclusive($"CUDA device unavailable: {result}.");
            }
            result.Ok();
        }
        catch (DllNotFoundException)
        {
            Assert.Inconclusive("NVIDIA display driver unavailable.");
        }
    }
}
