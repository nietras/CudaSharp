using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CudaSharp.Vision;

namespace CudaSharp.Mnist;

public partial class Program
{
    static async Task TrainVision(string[] args)
    {
        if (args.Contains("--help"))
        {
            Console.WriteLine(TrainingOptions.Help);
            return;
        }
        var options = TrainingOptions.Parse(args);
        var start = Stopwatch.GetTimestamp();
        var data = await TrainingData.Load(options);
        var loaded = Stopwatch.GetTimestamp();
        var train = data.Train;
        var model = options.Model.Build(data.Classes);
        using var trainer = model.Compile(train, options.BatchSize, options.Optimizer,
            seed: options.Seed, fuse: options.Fuse, precision: options.Precision);
        var compiled = Stopwatch.GetTimestamp();
        var training = new ImageTraining(trainer, train);
        var prepared = Stopwatch.GetTimestamp();
        var fit = options.Fit;
        var count = options.SamplesPerEpoch ?? train.Count;
        var firstCount = options.FullFirstEpoch ? train.Count : count;
        Console.WriteLine($"{data.Name} {options.Model.Name} {train.Format}, {trainer.ParameterCount:N0} parameters, " +
            $"batch {options.BatchSize}, {trainer.Precision}, fusion {options.Fuse}, {options.Optimizer}, " +
            $"peak LR {fit.PeakRate}, decay {fit.WeightDecay}, seed {trainer.Seed}");
        if (options.OneCycle)
        {
            var updates = checked(training.UpdatesFor(firstCount) + (fit.Epochs - 1) * training.UpdatesFor(count));
            var cycle = TrainingSchedules.OneCycle(fit.PeakRate!.Value, updates,
                trainer.Updates, weightDecay: fit.WeightDecay);
            fit = new ImageFitOptions(fit.Epochs, cycle) { Augmentation = fit.Augmentation, Patience = fit.Patience };
            Console.WriteLine("One Cycle: 30% cosine rise, inverse momentum 0.95 -> 0.85 -> 0.95");
        }
        if (options.ReplayHard || options.SamplesPerEpoch.HasValue || options.UniformSampling)
        {
            var sampler = options.ReplayHard
                ? ImageSamplers.ReplayHard(options.ReplayFraction, samplesPerEpoch: count)
                : ImageSamplers.Subset(count);
            var groupLocal = !options.UniformSampling && options.Dataset.IsImageNet() && count < train.Count;
            fit = fit with
            {
                Sampler = SelectDraws,
                GroupLocalSampling = groupLocal
            };
            Console.WriteLine($"Training draws: {firstCount:N0} in epoch one, {count:N0} thereafter, " +
                $"hard replay: {options.ReplayFraction:P0}, fresh sampling: {(groupLocal ? "group-local" : "uniform")}");

            int SelectDraws(EpochContext epoch, Random random, ReadOnlySpan<ImageSample> previous, Span<int> order) =>
                epoch.Epoch == 1 && options.FullFirstEpoch ? firstCount : sampler(epoch, random, previous, order);
        }
        if (fit.Augmentation != default)
        {
            Console.WriteLine($"GPU augmentation: reflection padding {fit.Augmentation.Padding}, flip {fit.Augmentation.HorizontalFlip}");
        }
        Console.WriteLine($"Data {Stopwatch.GetElapsedTime(start, loaded).TotalMilliseconds:F2} ms, " +
            $"model and CUDA init {Stopwatch.GetElapsedTime(loaded, compiled).TotalMilliseconds:F2} ms, " +
            $"training graph setup {Stopwatch.GetElapsedTime(compiled, prepared).TotalMilliseconds:F2} ms");

        var fitStart = Stopwatch.GetTimestamp();
        var selected = training.Fit(fit, options.Best ? data.Evaluation : null, Report);
        var fitTime = Stopwatch.GetElapsedTime(fitStart);
        if (selected.HasValidation)
        {
            Score($"Best epoch {selected.Epoch}", selected.Validation);
        }
        else
        {
            var scoreStart = Stopwatch.GetTimestamp();
            var result = trainer.EvaluateImages(data.Evaluation);
            Score(data.SplitName, result, Stopwatch.GetElapsedTime(scoreStart));
        }
        Console.WriteLine($"Fit {fitTime.TotalMilliseconds:F2} ms, total through scoring {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F2} ms");
        if (options.Save != null)
        {
            var exportStart = Stopwatch.GetTimestamp();
            using (var stream = File.Create(options.Save))
            {
                trainer.ExportOnnx(stream);
            }
            Console.WriteLine($"ONNX export {Stopwatch.GetElapsedTime(exportStart).TotalMilliseconds:F2} ms");
        }

        void Report(VisionEpoch epoch)
        {
            var metrics = epoch.Training;
            var elapsed = training.LastEpochDuration;
            Console.WriteLine($"Epoch {epoch.Epoch}: {metrics.Samples:N0} samples, loss {metrics.Loss:F4}, " +
                $"train {1 - metrics.Error:P2}, {elapsed.TotalMilliseconds:F2} ms ({metrics.Samples / elapsed.TotalSeconds:N0} images/s)");
            if (epoch.HasValidation)
            {
                Score(data.SplitName, epoch.Validation, training.LastValidationDuration);
            }
            if (epoch.Epoch <= options.TrainScoreEpochs)
            {
                var scoreStart = Stopwatch.GetTimestamp();
                var result = trainer.EvaluateImages(train);
                Score("Training split (inference)", result, Stopwatch.GetElapsedTime(scoreStart));
            }
        }

        static void Score(string name, VisionMetrics metrics, TimeSpan? elapsed = null)
        {
            var timing = elapsed.HasValue ? $", {elapsed.Value.TotalMilliseconds:F2} ms" : "";
            Console.WriteLine($"{name}: {metrics.Samples:N0} samples, loss {metrics.Loss:F4}, accuracy {1 - metrics.Error:P2}{timing}");
        }
    }
}
