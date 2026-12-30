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
    ImageSample[] _results = [];

    /// <summary>Uses the trainer's current seed, including after a checkpoint restore.</summary>
    public ImageTraining(VisionTrainer trainer, ImageDataset dataset)
    {
        ArgumentNullException.ThrowIfNull(trainer);
        trainer.CheckDataset(dataset);
        _trainer = trainer;
        _dataset = dataset;
        _order = new int[dataset.Count];
        UpdatesPerEpoch = UpdatesFor(dataset.Count);
        trainer.PrepareImages(dataset.Format, dataset.Count % trainer.BatchSizeLimit);
    }

    /// <summary>Overrides the seed for shuffle and augmentation only. Supply the same override when resuming.</summary>
    public ImageTraining(VisionTrainer trainer, ImageDataset dataset, int seed)
        : this(trainer, dataset) => _dataSeed = seed;

    /// <summary>Optimizer updates in a complete epoch including its partial last batch.</summary>
    public int UpdatesPerEpoch { get; }

    /// <summary>Returns the update count for a subset, including the exact partial batch.
    /// Use this to size absolute schedules such as <see cref="TrainingSchedules.OneCycle"/>.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public int UpdatesFor(int samples)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(samples);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(samples, _dataset.Count);
        return (samples - 1) / _trainer.BatchSizeLimit + 1;
    }

    /// <summary>Completed draws in the current or last attempted epoch, enabled by TrackSamples,
    /// Sampler or BatchCompleted. The buffer is reused on the next epoch. Validation and best-state restoration
    /// do not replace these training results.</summary>
    public ReadOnlyMemory<ImageSample> Samples { get; private set; }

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
        var options = new ImageFitOptions(1, learningRate) { WeightDecay = weightDecay };
        return Fit(options, cancellationToken: cancellationToken).Training;
    }

    /// <summary>Shuffles and trains every sample once using an absolute optimizer schedule.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public VisionMetrics TrainEpoch(Func<int, TrainingParameters> schedule, ImageAugmentation augmentation = default,
        CancellationToken cancellationToken = default)
    {
        var options = new ImageFitOptions(1, schedule) { Augmentation = augmentation };
        return Fit(options, cancellationToken: cancellationToken).Training;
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
        Samples = default;
        var rate = options.LearningRate;
        var rateBatches = 0;
        var rateOffset = 0;
        var settings = new ImageEpochSettings(options.Schedule ?? DefaultSchedule, options.Augmentation);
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

        TrainingParameters DefaultSchedule(int update) => new(rate!(update + rateOffset), options.WeightDecay);

        VisionMetrics Train(int epoch)
        {
            var start = Stopwatch.GetTimestamp();
            var first = _trainer.Updates;
            var seed = unchecked((_dataSeed ?? _trainer.Seed) + first * (int)0x9E3779B9);
            var context = new EpochContext(epoch, options.Epochs, first, UpdatesPerEpoch, previous);
            var count = SelectSamples(options, context, seed);
            var batches = UpdatesFor(count);
            if (options.PeakRate is float peakRate && batches != rateBatches)
            {
                // Each epoch occupies one equal portion of the curve even if future budgets are unknown.
                rate = LearningRates.WarmupCosine(peakRate, checked(options.Epochs * batches));
                rateBatches = batches;
                rateOffset = (epoch - 1) * batches - first;
            }
            if (options.TuneEpoch != null)
            {
                settings = options.TuneEpoch(context with { UpdatesPerEpoch = batches }, settings);
                ArgumentNullException.ThrowIfNull(settings.Schedule);
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (settings.Augmentation.Padding >= Math.Min(_dataset.Width, _dataset.Height))
            {
                throw new ArgumentException("Reflection padding must be smaller than each image dimension.", nameof(options));
            }
            Samples = default;
            Memory<ImageSample> results = default;
            if (options.TrackSamples || options.Sampler != null || options.BatchCompleted != null)
            {
                if (_results.Length < count)
                {
                    _results = new ImageSample[count];
                }
                results = _results.AsMemory(0, count);
            }
            var readerSeed = seed ^ 0x5A17D3E9;
            var readerRandom = new Random(readerSeed);
            var sample = settings.Augmentation.CreateSampler(readerSeed);
            var metrics = _trainer.RunDataset(_dataset, _order.AsMemory(0, count), readerRandom, Parameters,
                cancellationToken, sample, results, Completed);
            LastEpochDuration = Stopwatch.GetElapsedTime(start);
            LastValidationDuration = TimeSpan.Zero;
            return metrics;

            BatchContext Batch(int update, int samples) => new(epoch, update - first + 1, batches, samples, update);

            void Completed(int offset, ReadOnlySpan<ImageSample> draws)
            {
                Samples = results[..(offset + draws.Length)];
                options.BatchCompleted?.Invoke(Batch(first + offset / _trainer.BatchSizeLimit, draws.Length), draws);
            }

            TrainingParameters Parameters(int update, int samples)
            {
                var parameters = settings.Schedule(update);
                if (options.TuneBatch == null)
                {
                    return parameters;
                }
                return options.TuneBatch(Batch(update, samples), parameters);
            }
        }

        void Report(VisionEpoch epoch)
        {
            previous = epoch;
            progress?.Invoke(epoch);
        }
    }

    int SelectSamples(ImageFitOptions options, EpochContext context, int seed)
    {
        var random = new Random(seed);
        if (options.Sampler is not { } sampler)
        {
            _dataset.Shuffle(_order, random);
            return _order.Length;
        }
        _dataset.ShuffleForSampling(_order, random, options.GroupLocalSampling);
        var count = sampler(context, random, Samples.Span, _order);
        if (count <= 0 || count > _order.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(sampler), "Return between one and the dataset size draws.");
        }
        var selected = _order.AsSpan(0, count);
        if (selected.ContainsAnyExceptInRange(0, _dataset.Count - 1))
        {
            throw new ArgumentException("Sampler returned an index outside the training split.", nameof(sampler));
        }
        _dataset.GroupDraws(selected, random);
        return count;
    }
}
