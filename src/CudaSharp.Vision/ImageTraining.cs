using System;
using System.Diagnostics;
using System.Linq;
using System.Threading;

namespace CudaSharp.Vision;

/// <summary>Reusable shuffled epochs for a classification dataset. The caller owns the trainer and data.</summary>
/// <remarks>Prepares <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graphs</see>
/// once. Shuffle, reader and device augmentation use separate seeded streams. Each epoch derives them
/// from its starting optimizer update, so restoring a checkpoint also restores the next epoch's draws.</remarks>
public sealed class ImageTraining
{
    readonly VisionTrainer _trainer;
    readonly ImageDataset _dataset;
    readonly int[] _order;
    readonly int? _dataSeed;

    /// <summary>Uses the trainer's current seed, including after a checkpoint restore.</summary>
    public ImageTraining(VisionTrainer trainer, ImageDataset dataset)
    {
        ArgumentNullException.ThrowIfNull(trainer);
        trainer.CheckDataset(dataset);
        _trainer = trainer;
        _dataset = dataset;
        _order = new int[dataset.Count];
        UpdatesPerEpoch = (dataset.Count - 1) / trainer.BatchSizeLimit + 1;
        trainer.PrepareImages(dataset.Format, dataset.Count % trainer.BatchSizeLimit);
    }

    /// <summary>Overrides the seed for shuffle and augmentation only. Supply the same override when resuming.</summary>
    public ImageTraining(VisionTrainer trainer, ImageDataset dataset, int seed)
        : this(trainer, dataset) => _dataSeed = seed;

    /// <summary>Optimizer updates in a complete epoch including its partial last batch.</summary>
    public int UpdatesPerEpoch { get; }

    /// <summary>Time spent shuffling, reading and training the last completed epoch, excluding validation.</summary>
    public TimeSpan LastEpochDuration { get; private set; }

    /// <summary>Time spent reading and scoring the last epoch's validation split, or zero without validation.</summary>
    public TimeSpan LastValidationDuration { get; private set; }

    /// <summary>Creates a schedule starting at the current optimizer update, with 10% linear warmup
    /// followed by cosine decay to 1% of the peak. The final rate is held after the requested epochs.</summary>
    public Func<int, float> WarmupCosine(int epochs, float peakRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        var steps = checked(epochs * UpdatesPerEpoch);
        return LearningRates.WarmupCosine(peakRate, steps, _trainer.Updates);
    }

    /// <summary>Creates a one-cycle schedule starting at the current optimizer update, including
    /// partial batches. Plain SGD without velocity cycles only the learning rate.</summary>
    /// <remarks>For custom cycle bounds use <see cref="TrainingSchedules.OneCycle"/>.
    /// See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public Func<int, TrainingParameters> OneCycle(int epochs, float peakRate, float weightDecay = 0,
        bool cycleMomentum = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        var steps = checked(epochs * UpdatesPerEpoch);
        return TrainingSchedules.OneCycle(peakRate, steps, _trainer.Updates,
            cycleMomentum: cycleMomentum && _trainer.Optimizer is not Sgd { Momentum: 0 }, weightDecay: weightDecay);
    }

    /// <summary>Shuffles and trains every sample once. The schedule receives the absolute optimizer update.</summary>
    public VisionMetrics TrainEpoch(Func<int, float> learningRate, float weightDecay = 0,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(learningRate);
        TrainingParameters.CheckDecay(weightDecay);
        return TrainEpoch((update, _) => new(learningRate(update), weightDecay), default, cancellationToken);
    }

    /// <summary>Shuffles and trains every sample once using an absolute optimizer schedule.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public VisionMetrics TrainEpoch(Func<int, TrainingParameters> schedule, ImageAugmentation augmentation = default,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(schedule);
        return TrainEpoch((update, _) => schedule(update), augmentation, cancellationToken);
    }

    VisionMetrics TrainEpoch(Func<int, int, TrainingParameters> schedule,
        ImageAugmentation augmentation, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (augmentation.Padding >= Math.Min(_dataset.Width, _dataset.Height))
        {
            throw new ArgumentException("Reflection padding must be smaller than each image dimension.", nameof(augmentation));
        }
        var start = Stopwatch.GetTimestamp();
        var seed = unchecked((_dataSeed ?? _trainer.Seed) + _trainer.Updates * (int)0x9E3779B9);
        _dataset.Shuffle(_order, new Random(seed));
        var readerSeed = seed ^ 0x5A17D3E9;
        var readerRandom = new Random(readerSeed);
        var sample = augmentation.CreateSampler(readerSeed);
        var metrics = _trainer.RunDataset(_dataset, _order, readerRandom, schedule, cancellationToken, sample);
        LastEpochDuration = Stopwatch.GetElapsedTime(start);
        LastValidationDuration = TimeSpan.Zero;
        return metrics;
    }

    /// <summary>Trains with per-epoch validation and restores the weights and optimizer state with lowest
    /// validation loss. Supply a held-out split, not the final test set.</summary>
    public VisionEpoch Fit(int epochs, ImageDataset validation, Func<int, float> learningRate,
        float weightDecay = 0, Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(validation);
        var options = new ImageFitOptions(epochs, learningRate) { WeightDecay = weightDecay };
        return Fit(options, validation, progress, cancellationToken);
    }

    /// <summary>Trains through the last epoch without checkpointing, or, with a validation split,
    /// returns and restores the lowest-loss epoch. Subsequent epochs derive the next shuffle and
    /// augmentation stream from the restored update count rather than the last attempted epoch.</summary>
    public VisionEpoch Fit(ImageFitOptions options, ImageDataset? validation = null,
        Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        cancellationToken.ThrowIfCancellationRequested();
        var schedule = options.Schedule;
        if (schedule == null)
        {
            var rate = options.LearningRate ?? WarmupCosine(options.Epochs, options.PeakRate!.Value);
            schedule = update => new(rate(update), options.WeightDecay);
        }
        var settings = new ImageEpochSettings(schedule, options.Augmentation);
        VisionEpoch? previous = null;
        Func<VisionMetrics>? validate = null;
        if (validation != null)
        {
            _trainer.CheckDataset(validation);
            var order = Enumerable.Range(0, validation.Count).ToArray();
            validate = () =>
            {
                var start = Stopwatch.GetTimestamp();
                var metrics = _trainer.RunDataset(validation, order, null, null, cancellationToken);
                LastValidationDuration = Stopwatch.GetElapsedTime(start);
                return metrics;
            };
        }
        else if (options.Patience != null)
        {
            throw new ArgumentException("Early stopping requires a validation split.", nameof(validation));
        }
        return _trainer.FitCore(options.Epochs, Train, validate, Report, cancellationToken, options.Patience);

        VisionMetrics Train(int epoch)
        {
            var first = _trainer.Updates;
            if (options.TuneEpoch != null)
            {
                var context = new EpochContext(epoch, options.Epochs, first, UpdatesPerEpoch, previous);
                settings = options.TuneEpoch(context, settings);
                ArgumentNullException.ThrowIfNull(settings.Schedule);
            }
            return TrainEpoch(Parameters, settings.Augmentation, cancellationToken);

            TrainingParameters Parameters(int update, int samples)
            {
                var parameters = settings.Schedule(update);
                if (options.TuneBatch == null)
                {
                    return parameters;
                }
                var batch = new BatchContext(epoch, update - first + 1, UpdatesPerEpoch, samples, update);
                return options.TuneBatch(batch, parameters);
            }
        }

        void Report(VisionEpoch epoch)
        {
            previous = epoch;
            progress?.Invoke(epoch);
        }
    }
}
