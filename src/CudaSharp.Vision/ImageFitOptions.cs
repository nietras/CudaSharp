using System;

namespace CudaSharp.Vision;

/// <summary>Start of a one-based epoch within this fit. Update is the absolute number of completed
/// updates. Previous contains the preceding epoch's metrics, or null at the start of a fit.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
public readonly record struct EpochContext(int Epoch, int Epochs, int Update, int UpdatesPerEpoch, VisionEpoch? Previous)
{
}

/// <summary>Schedule and transforms used for one shuffled training epoch.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
public readonly record struct ImageEpochSettings(Func<int, TrainingParameters> Schedule, ImageAugmentation Augmentation)
{
}

/// <summary>One-based epoch and batch within this fit, actual sample count including tails,
/// and zero-based absolute optimizer update before the batch.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
public readonly record struct BatchContext(int Epoch, int Batch, int BatchesPerEpoch, int Samples, int Update)
{
}

/// <summary>Reusable settings for a run of shuffled image epochs, independent of model and dataset.</summary>
/// <remarks>Bitwise replay requires the same device, software, model, fusion, batch size, seeds,
/// ordered data and parameters. To resume at an epoch boundary, reuse the original absolute schedule
/// rather than starting a new warmup. Changing the schedule or stopping policy does not require recapturing
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graphs</see>.
/// Checkpoints do not store callbacks, their external state or previous validation metrics.</remarks>
/// <example>
/// <code>
/// var training = new ImageTraining(trainer, train);
/// var cycle = training.OneCycle(epochs: 20, peakRate: 0.003f);
/// var options = new ImageFitOptions(20, cycle)
/// {
///     Augmentation = new(4, horizontalFlip: true),
///     TuneEpoch = (e, s) => e.Epoch == e.Epochs ? s with { Augmentation = default } : s,
///     TuneBatch = (b, p) => p with { WeightDecay = b.Batch == 1 ? 0 : 0.01f }
/// };
/// var best = training.Fit(options with { Patience = 3 }, validation);
/// var testMetrics = trainer.EvaluateImages(test);
/// </code>
/// </example>
public sealed record ImageFitOptions
{
    /// <summary>Starts a new warmup and cosine decay at the current optimizer update on each fit.</summary>
    public ImageFitOptions(int epochs, float peakRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        LearningRates.CheckRate(peakRate, nameof(peakRate));
        Epochs = epochs;
        PeakRate = peakRate;
    }

    /// <summary>Uses an absolute optimizer-update schedule, including after a checkpoint restore.
    /// Pass a constant lambda for a fixed rate, or a schedule from <see cref="LearningRates"/>.</summary>
    public ImageFitOptions(int epochs, Func<int, float> learningRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        ArgumentNullException.ThrowIfNull(learningRate);
        Epochs = epochs;
        LearningRate = learningRate;
    }

    /// <summary>Uses a complete absolute optimizer schedule such as <see cref="TrainingSchedules.OneCycle"/>.
    /// Supply weight decay in the schedule rather than separately.</summary>
    public ImageFitOptions(int epochs, Func<int, TrainingParameters> schedule)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        ArgumentNullException.ThrowIfNull(schedule);
        Epochs = epochs;
        Schedule = schedule;
    }

    /// <summary>Maximum number of full passes over the training split.</summary>
    public int Epochs { get; }

    /// <summary>Peak rate of the per-fit schedule, or null when using an absolute schedule.</summary>
    public float? PeakRate { get; }

    /// <summary>Absolute rate-only schedule, if supplied.</summary>
    public Func<int, float>? LearningRate { get; }

    /// <summary>Absolute schedule for all optimizer parameters, if supplied.</summary>
    public Func<int, TrainingParameters>? Schedule { get; }

    /// <summary>Runs before each training epoch. The returned settings carry over to the next
    /// epoch, allowing validation-driven changes to the schedule and augmentation.</summary>
    public Func<EpochContext, ImageEpochSettings, ImageEpochSettings>? TuneEpoch { get; init; }

    /// <summary>Runs after the schedule, before reading each training batch. Overrides affect
    /// only this update. Neither policy runs during validation.</summary>
    public Func<BatchContext, TrainingParameters, TrainingParameters>? TuneBatch { get; init; }

    /// <summary>Optional per-image transforms after the dataset reader, never applied to validation or prediction.</summary>
    public ImageAugmentation Augmentation { get; init; }

    /// <summary>Nonnegative decay per update, interpreted by the compiled optimizer.</summary>
    public float WeightDecay
    {
        get;
        init
        {
            TrainingParameters.CheckDecay(value);
            if (Schedule != null && value != 0)
            {
                throw new ArgumentException("Supply weight decay in the complete schedule.", nameof(WeightDecay));
            }
            field = value;
        }
    }

    /// <summary>Stop after this many consecutive epochs without a lower validation loss.
    /// Null disables early stopping. A positive value requires a validation split.</summary>
    public int? Patience
    {
        get;
        init
        {
            if (value is <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(Patience));
            }
            field = value;
        }
    }
}
