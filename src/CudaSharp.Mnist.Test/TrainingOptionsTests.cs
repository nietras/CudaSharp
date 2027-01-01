using System;
using CudaSharp.Vision;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.Mnist.Test;

/// <summary>Checks training policies before any download or device initialization.</summary>
[TestClass]
public sealed class TrainingOptionsTests
{
    /// <summary>The reference recipe is the default and probes do not change its learning-rate schedule.</summary>
    [TestMethod]
    public void FfcvRecipeDefaultsAndSchedule()
    {
        var options = Program.ParseFfcv(["--ffcv-resnet18", "--data-dir", "data"]);
        Assert.AreEqual(1024, options.Batch);
        Assert.AreEqual(VisionPrecision.Float16, options.Precision);
        Assert.IsNull(options.ProbeSteps);
        Assert.ThrowsExactly<ArgumentException>(() => Program.ParseFfcv(
            ["--ffcv-resnet18", "--data-dir", "data", "--probe-size", "192"]));
        var smoke = Program.ParseFfcv(["--ffcv-resnet18", "--data-dir", "data", "--probe-steps", "2", "--smoke"]);
        Assert.IsTrue(smoke.Smoke);
        Assert.AreEqual(2, smoke.ProbeSteps);
        const int batches = 1251;
        Assert.AreEqual(0.00005f, Program.FfcvLearningRate(0, batches, 0.5f));
        Assert.AreEqual(0.5f, Program.FfcvLearningRate(2 * batches, batches, 0.5f));
        Assert.AreEqual(1f / 7, Program.FfcvLearningRate(12 * batches, batches, 0.5f));
        Assert.AreEqual(0f, Program.FfcvLearningRate(16 * batches, batches, 0.5f));
    }

    /// <summary>Precision is independent of the selected dataset and model.</summary>
    [TestMethod]
    [DataRow("fp32", VisionPrecision.Float32)]
    [DataRow("bf16", VisionPrecision.BFloat16)]
    [DataRow("fp16", VisionPrecision.Float16)]
    public void ConfiguresPrecision(string value, VisionPrecision precision)
    {
        var options = TrainingOptions.Parse(["--precision", value]);
        Assert.AreEqual(precision, options.Precision);
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--precision", "fp8"]));
    }

    /// <summary>ViT uses image-size-appropriate patches and accepts explicit optimizer overrides.</summary>
    [TestMethod]
    [DataRow("vit-tiny", 192)]
    [DataRow("vit-small", 384)]
    public void ConfiguresVisionTransformer(string name, int width)
    {
        var options = TrainingOptions.Parse(["--dataset", "cifar-10", "--network", name]);
        var model = VisionLayer.Input(3, 32, 32).Apply(options.Model.Build(10));
        StringAssert.Contains(model.Summary(), $"{width} x 8 x 8");
        Assert.AreEqual(10, model.Elements);
        Assert.AreEqual(0.05f, options.Fit.WeightDecay);
        var noDecay = TrainingOptions.Parse(["--dataset", "cifar-10", "--network", name, "--weight-decay", "0"]);
        Assert.AreEqual(0f, noDecay.Fit.WeightDecay);
    }

    /// <summary>Model selection must not consume a benchmark's test labels.</summary>
    [TestMethod]
    [DataRow("mnist")]
    [DataRow("fashion")]
    [DataRow("cifar10")]
    [DataRow("cifar100")]
    public void BestRequiresHoldout(string dataset)
    {
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--dataset", dataset, "--best"]));
        var options = TrainingOptions.Parse(["--best", "--validation-size", "5000", "--dataset", dataset]);
        Assert.IsTrue(options.Best);
        Assert.AreEqual(5000, options.ValidationSize);
    }

    /// <summary>Standard dataset spellings select the same fast presets as their compact aliases.</summary>
    [TestMethod]
    [DataRow("cifar-10", "cifar10", "airbench")]
    [DataRow("cifar-100", "cifar100", "resnet")]
    [DataRow("imagenet-100", "imagenet100", "mobile")]
    [DataRow("imagenet-1000", "imagenet1000", "mobile")]
    public void ResolvesDatasetPresetsAndDeterminism(string name, string alias, string network)
    {
        var options = TrainingOptions.Parse(["--dataset", name, "--data-dir", "data", "--deterministic"]);
        var other = TrainingOptions.Parse(["--dataset", alias, "--data-dir", "data"]);
        Assert.AreEqual(other.Dataset, options.Dataset);
        Assert.AreEqual(network, options.Model.Name);
        Assert.AreEqual(other.Fit, options.Fit);
        Assert.AreEqual(other.Seed, options.Seed);
    }

    /// <summary>Parses optimizer-specific options independently of argument order and rejects invalid combinations.</summary>
    [TestMethod]
    public void ConfiguresOptimizerAndDecay()
    {
        var options = TrainingOptions.Parse(["--momentum", "0.8", "--optimizer", "nesterov", "--weight-decay", "0.01"]);
        Assert.IsTrue(options.Optimizer is Sgd { Momentum: 0.8f, Nesterov: true });
        Assert.AreEqual(0.01f, options.Fit.WeightDecay);
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--momentum", "0.5"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--optimizer", "nesterov", "--momentum", "0"]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => TrainingOptions.Parse(["--weight-decay", "-1"]));
    }

    /// <summary>One Cycle needs velocity for SGD and must not silently ignore a fixed momentum.</summary>
    [TestMethod]
    public void OneCycleSelectsMomentumAndRejectsConflictingOverrides()
    {
        var options = TrainingOptions.Parse(["--one-cycle", "--optimizer", "sgd"]);
        Assert.IsTrue(options.OneCycle);
        Assert.IsTrue(options.Optimizer is Sgd { Momentum: > 0, Nesterov: false });
        Assert.ThrowsExactly<ArgumentException>(() =>
            TrainingOptions.Parse(["--optimizer", "sgd", "--momentum", "0.7", "--one-cycle"]));
    }

    /// <summary>A training draw budget is independent of the validation split.</summary>
    [TestMethod]
    public void ConfiguresReplayAndDrawBudget()
    {
        var options = TrainingOptions.Parse(["--samples-per-epoch", "123", "--one-cycle", "--replay-hard"]);
        Assert.AreEqual(123, options.SamplesPerEpoch);
        Assert.IsTrue(options.ReplayHard);
        Assert.AreEqual(0, options.ValidationSize);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => TrainingOptions.Parse(["--samples-per-epoch", "0"]));
    }

    /// <summary>Supports a full first epoch and uniform fresh draws with an explicit replay share.</summary>
    [TestMethod]
    public void ConfiguresSamplingExperiment()
    {
        var options = TrainingOptions.Parse(["--epochs", "16", "--samples-per-epoch", "1000",
            "--full-first-epoch", "--uniform-sampling", "--replay-fraction", "0.4", "--train-score-epochs", "3"]);
        Assert.AreEqual(0.4, options.ReplayFraction);
        Assert.IsTrue(options.FullFirstEpoch);
        Assert.IsTrue(options.UniformSampling);
        Assert.AreEqual(3, options.TrainScoreEpochs);
        Assert.IsFalse(TrainingOptions.Parse(["--replay-fraction", "0"]).ReplayHard);
        Assert.AreEqual(0.2, TrainingOptions.Parse(["--replay-hard"]).ReplayFraction);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => TrainingOptions.Parse(["--replay-fraction", "1"]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => TrainingOptions.Parse(["--replay-fraction", "NaN"]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => TrainingOptions.Parse(["--train-score-epochs", "2"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--replay-hard", "--replay-fraction", "0"]));
    }

    /// <summary>Early stopping cannot implicitly use a test split for selection.</summary>
    [TestMethod]
    public void PatienceRequiresValidationAndEnablesSelection()
    {
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--patience", "2"]));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            TrainingOptions.Parse(["--validation-size", "5000", "--patience", "0"]));
        var options = TrainingOptions.Parse(["--patience", "2", "--epochs", "12", "--validation-size", "5000"]);
        Assert.IsTrue(options.Best);
        Assert.AreEqual(2, options.Fit.Patience);
        Assert.AreEqual(12, options.Fit.Epochs);
    }

    /// <summary>Bitmap downsampling is independent of the network's final crop size.</summary>
    [TestMethod]
    public void ConfiguresImageNetBitmapCache()
    {
        var options = TrainingOptions.Parse(["--dataset", "imagenet-100", "--data-dir", "data",
            "--bitmap-cache", "cache", "--bitmap-size", "160", "--image-size", "128"]);
        Assert.AreEqual("cache", options.BitmapCache);
        Assert.AreEqual(160, options.BitmapSize);
        Assert.AreEqual(128, options.ImageSize);
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--bitmap-cache", "cache"]));
        Assert.ThrowsExactly<ArgumentException>(() =>
            TrainingOptions.Parse(["--dataset", "imagenet", "--data-dir", "data", "--bitmap-size", "160"]));
    }

    /// <summary>Explicit network or layout overrides cannot bypass dataset validation.</summary>
    [TestMethod]
    public void RejectsIncompatibleOptions()
    {
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--dataset", "mnist", "--augment"]));
        Assert.ThrowsExactly<ArgumentException>(() =>
            TrainingOptions.Parse(["--dataset", "imagenet-100", "--data-dir", "data", "--augment"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--network", "compact", "--dataset", "other"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--bit1", "--dataset", "cifar10"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--dataset", "imagenet"]));
        Assert.ThrowsExactly<ArgumentException>(() => TrainingOptions.Parse(["--fashion", "--network", "airbench"]));
    }
}
