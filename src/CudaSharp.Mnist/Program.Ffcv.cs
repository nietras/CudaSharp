using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CudaSharp.Vision;

namespace CudaSharp.Mnist;

public partial class Program
{
    const int FfcvBatchSize = 1024;
    const int FfcvEpochs = 16;
    const int FfcvValidationBatchSize = 512;
    const ImageFormat FfcvFormat = ImageFormat.ImageNetBgr24;

    static async Task TrainFfcvResNet18(string[] args)
    {
        if (args.Contains("--help"))
        {
            Console.WriteLine("""
                --ffcv-resnet18 --data-dir PATH [--bitmap-cache PATH] [--bitmap-size N]
                                [--batch-size N] [--seed N] [--precision fp16|bf16]
                                [--probe-steps N [--probe-size 160|192 | --smoke]] [--save MODEL.onnx]
                Native FFCV-style ImageNet-1K ResNet-18 with BlurPool. Fixed 16-epoch recipe:
                12 epochs at 160, 4 at 192, final 256-pixel validation with flip TTA.
                Defaults: FP16 with dynamic loss scaling, batch 1024, full batches only.
                A non-default batch scales the peak learning rate and is a recipe variant.
                A probe runs only N full batches at one resolution, then exits without scoring.
                --smoke runs N batches at each resolution and scores one validation batch.
                """);
            return;
        }
        var options = ParseFfcv(args);
        var start = Stopwatch.GetTimestamp();
        var (train, validation) = await ImageNetDataset.OpenAsync(options.Directory, 0, DatasetKind.ImageNet1000,
            options.BitmapCache, options.BitmapSize);
        if (train.Classes != 1000 || validation.Classes != 1000 ||
            train.Count != 1_281_167 || validation.Count != 50_000)
        {
            throw new InvalidDataException("Expected full ImageNet-1K with 1,000 classes, " +
                $"got {train.Count:N0} training images ({train.Classes} classes) and " +
                $"{validation.Count:N0} validation images ({validation.Classes} classes).");
        }
        var optimizer = new Sgd(0.9f);
        var numerics = new VisionTrainingNumerics(0.1f, DynamicLossScaling: options.Precision == VisionPrecision.Float16,
            ExcludeBatchNormFromDecay: true, FanOutInitialization: true);
        var batches = train.Count / options.Batch;
        var probe = options.ProbeSteps != null;
        var validationBatch = options.Batch == FfcvBatchSize ? FfcvValidationBatchSize :
            Math.Clamp(options.Batch * 9 / 16, 1, FfcvValidationBatchSize);
        var count = checked((options.ProbeSteps ?? batches) * options.Batch);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, train.Count, nameof(options.ProbeSteps));
        var peak = 0.5f * options.Batch / FfcvBatchSize;
        var model = VisionModels.FfcvResNet18(train.Classes);
        using var state = new MemoryStream();
        Console.WriteLine($"ImageNet-1K FFCV-style ResNet-18, {options.Precision}, batch {options.Batch}, seed {options.Seed}, " +
            $"peak LR {peak}, {count:N0} draws per epoch, {(options.BitmapCache == null ? "source images" : "CudaSharp bitmap cache")}");
        Console.WriteLine("Published FFCV reference: one A100, 35.0 min, 66.9% top-1, 86.8% top-5; " +
            "this run uses CudaSharp kernels, image ordering and preprocessing.");
        if (options.Batch != FfcvBatchSize || options.Precision != VisionPrecision.Float16)
        {
            Console.WriteLine("Recipe variant: batch size or precision differs from the published reference.");
        }
        if (probe && !options.Smoke)
        {
            RunPhase(options.ProbeSize, 1, 1);
            return;
        }
        if (!probe)
        {
            Console.WriteLine("Checking GPU capacity for the later training and validation phases.");
            CheckCapacity(192, options.Batch);
            CheckCapacity(256, validationBatch);
        }
        RunPhase(160, 1, options.Smoke ? 1 : 12);
        RunPhase(192, options.Smoke ? 2 : 13, options.Smoke ? 1 : 4);

        var validationStart = Stopwatch.GetTimestamp();
        using var evaluator = Compile(256, validationBatch);
        state.Position = 0;
        evaluator.RestoreForResize(state);
        var validationCount = options.Smoke ? validationBatch : validation.Count;
        var score = ScoreFfcv(evaluator, validation.AsDataset(256, FfcvFormat), validationCount);
        var total = Stopwatch.GetElapsedTime(start);
        var scoring = options.Smoke ? "Smoke validation (not a benchmark)" : "Validation";
        Console.WriteLine($"{scoring}: {validationCount:N0} samples, top-1 {score.Top1:P2}, top-5 {score.Top5:P2}, " +
            $"setup and scoring {Stopwatch.GetElapsedTime(validationStart).TotalSeconds:F2} s");
        Console.WriteLine($"Total through scoring: {total.TotalSeconds:F2} s ({total.TotalMinutes:F2} min)");
        if (options.Save != null)
        {
            using var output = File.Create(options.Save);
            evaluator.ExportOnnx(output);
        }

        VisionTrainer Compile(int size, int batch)
        {
            var input = VisionLayer.Input(3, size, size);
            var output = input.Apply(model);
            Console.WriteLine($"Preparing {size}x{size}, batch {batch}");
            try
            {
                var trainer = new VisionTrainer(output, batch, optimizer, options.Precision, numerics, seed: options.Seed);
                try
                {
                    trainer.PrepareImages(FfcvFormat);
                    return trainer;
                }
                catch
                {
                    trainer.Dispose();
                    throw;
                }
            }
            catch (CudaException<nvcuda.CUresult> e) when (e.Result == nvcuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY)
            {
                throw new InvalidOperationException($"Insufficient GPU memory for {size}x{size}, batch {batch}. " +
                    "Free GPU memory or use a smaller --batch-size as an explicit recipe variant.", e);
            }
        }

        void CheckCapacity(int size, int batch)
        {
            using var trainer = Compile(size, batch);
        }

        void RunPhase(int size, int firstEpoch, int epochs)
        {
            var setup = Stopwatch.GetTimestamp();
            using var trainer = Compile(size, options.Batch);
            if (state.Length != 0)
            {
                state.Position = 0;
                trainer.RestoreForResize(state);
            }
            var training = new ImageTraining(trainer, train.AsDataset(size, FfcvFormat));
            var fit = new ImageFitOptions(epochs, Schedule)
            {
                Sampler = ImageSamplers.Subset(count),
                GroupLocalSampling = true
            };
            Console.WriteLine($"Phase setup: {Stopwatch.GetElapsedTime(setup).TotalSeconds:F2} s");
            training.Fit(fit, progress: result =>
            {
                var elapsed = training.LastEpochDuration;
                Console.WriteLine($"Epoch {firstEpoch + result.Epoch - 1}: {result.Training.Samples:N0} samples, " +
                    $"loss {result.Training.Loss:F4}, top-1 {1 - result.Training.Error:P2}, " +
                    $"{elapsed.TotalSeconds:F2} s ({result.Training.Samples / elapsed.TotalSeconds:N0} images/s)");
                if (!double.IsFinite(result.Training.Loss))
                {
                    throw new InvalidOperationException("The training loss is not finite.");
                }
            });
            if (!probe || options.Smoke)
            {
                state.SetLength(0);
                trainer.SaveForResize(state);
            }
        }

        TrainingParameters Schedule(int update) => new(FfcvLearningRate(update, batches, peak), 5e-5f);
    }

    internal static float FfcvLearningRate(int update, int batches, float peak)
    {
        var epoch = (double)update / batches;
        return (float)(epoch < 2 ? peak * (0.0001 + 0.9999 * epoch / 2) : peak * (16 - epoch) / 14);
    }

    static (double Top1, double Top5) ScoreFfcv(VisionTrainer trainer, ImageDataset dataset, int samples)
    {
        var order = Enumerable.Range(0, samples).ToArray();
        var images = new byte[dataset.ImageBytes * trainer.BatchSizeLimit];
        var labels = new int[trainer.BatchSizeLimit];
        var original = new float[trainer.BatchSizeLimit * trainer.OutputSize];
        var flipped = new float[original.Length];
        var top1 = 0;
        var top5 = 0;
        for (var start = 0; start < order.Length; start += trainer.BatchSizeLimit)
        {
            var count = Math.Min(trainer.BatchSizeLimit, order.Length - start);
            var pixels = images.AsSpan(0, count * dataset.ImageBytes);
            var left = original.AsSpan(0, count * trainer.OutputSize);
            var right = flipped.AsSpan(0, left.Length);
            dataset.ReadBatch(order.AsMemory(start, count), pixels, labels.AsSpan(0, count));
            trainer.PredictImageLogits(pixels, dataset.Format, left);
            Parallel.For(0, count, i => FlipImage(images.AsSpan(i * dataset.ImageBytes, dataset.ImageBytes), dataset.Width));
            trainer.PredictImageLogits(pixels, dataset.Format, right);
            foreach (var value in left)
            {
                if (!float.IsFinite(value))
                {
                    throw new InvalidOperationException($"Non-finite original validation logit in batch at sample {start}.");
                }
            }
            foreach (var value in right)
            {
                if (!float.IsFinite(value))
                {
                    throw new InvalidOperationException($"Non-finite flipped validation logit in batch at sample {start}.");
                }
            }
            for (var i = 0; i < count; ++i)
            {
                var offset = i * trainer.OutputSize;
                var label = labels[i];
                var score = left[offset + label] + right[offset + label];
                var rank = 0;
                for (var c = 0; c < trainer.OutputSize && rank < 5; ++c)
                {
                    var other = left[offset + c] + right[offset + c];
                    if (other > score || (other == score && c < label))
                    {
                        ++rank;
                    }
                }
                top1 += rank == 0 ? 1 : 0;
                top5 += rank < 5 ? 1 : 0;
            }
        }
        return ((double)top1 / samples, (double)top5 / samples);
    }

    static void FlipImage(Span<byte> pixels, int width)
    {
        for (var row = 0; row < pixels.Length; row += 3 * width)
        {
            for (var x = 0; x < width / 2; ++x)
            {
                var left = row + 3 * x;
                var right = row + 3 * (width - 1 - x);
                for (var c = 0; c < 3; ++c)
                {
                    (pixels[left + c], pixels[right + c]) = (pixels[right + c], pixels[left + c]);
                }
            }
        }
    }

    internal sealed record FfcvOptions(string Directory, string? BitmapCache, int BitmapSize, int Batch,
        int Seed, VisionPrecision Precision, int? ProbeSteps, int ProbeSize, bool Smoke, string? Save);

    internal static FfcvOptions ParseFfcv(string[] args)
    {
        string? directory = null, cache = null, save = null;
        var bitmapSize = 256;
        var batch = FfcvBatchSize;
        var seed = 42;
        var precision = VisionPrecision.Float16;
        int? probeSteps = null, probeSize = null;
        var smoke = false;
        for (var i = 0; i < args.Length; ++i)
        {
            switch (args[i])
            {
                case "--ffcv-resnet18": break;
                case "--data-dir": directory = Value(); break;
                case "--bitmap-cache": cache = Value(); break;
                case "--bitmap-size": bitmapSize = Number(); break;
                case "--batch-size": batch = Number(); break;
                case "--seed": seed = Number(); break;
                case "--probe-steps": probeSteps = Number(); break;
                case "--probe-size": probeSize = Number(); break;
                case "--smoke": smoke = true; break;
                case "--save": save = Value(); break;
                case "--precision":
                    precision = Value() switch
                    {
                        "fp16" => VisionPrecision.Float16,
                        "bf16" => VisionPrecision.BFloat16,
                        _ => throw new ArgumentException("Expected fp16 or bf16.")
                    };
                    break;
                default: throw new ArgumentException($"Unknown FFCV option: {args[i]}.");
            }
            string Value()
            {
                var name = args[i++];
                if (i == args.Length || string.IsNullOrWhiteSpace(args[i]) || args[i].StartsWith("--", StringComparison.Ordinal))
                {
                    throw new ArgumentException($"Missing value for {name}.");
                }
                return args[i];
            }
            int Number() => int.Parse(Value(), CultureInfo.InvariantCulture);
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bitmapSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(batch, 1_281_167);
        if (probeSteps is <= 0 || (probeSize.HasValue && (!probeSteps.HasValue || probeSize is not (160 or 192))) ||
            (probeSteps.HasValue && save != null) || (smoke && (!probeSteps.HasValue || probeSize.HasValue)))
        {
            throw new ArgumentException("A probe requires positive steps and accepts either --probe-size 160|192 " +
                "or --smoke, and does not export a model.");
        }
        if (cache == null && bitmapSize != 256)
        {
            throw new ArgumentException("--bitmap-size requires --bitmap-cache.");
        }
        return new(directory, cache, bitmapSize, batch, seed, precision, probeSteps, probeSize ?? 160, smoke, save);
    }
}
