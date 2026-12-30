using System;

namespace CudaSharp.Vision;

/// <summary>Reusable settings for a run of shuffled image epochs, independent of model and dataset.</summary>
/// <remarks>Bitwise replay requires the same device, software, model, fusion, batch size, seeds,
/// ordered data and rates. To resume at an epoch boundary, reuse the original absolute schedule
/// rather than starting a new warmup. Changing the schedule or stopping policy does not require recapturing
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graphs</see>.</remarks>
/// <example>
/// <code>
/// var options = new ImageFitOptions(epochs: 20, peakRate: 0.003f) { WeightDecay = 0.01f };
/// var best = trainer.FitImages(train, options with { Patience = 3 }, validation);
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

    /// <summary>Maximum number of full passes over the training split.</summary>
    public int Epochs { get; }

    /// <summary>Peak rate of the per-fit schedule, or null when using an absolute schedule.</summary>
    public float? PeakRate { get; }

    /// <summary>Absolute schedule, or null for per-fit warmup and cosine decay.</summary>
    public Func<int, float>? LearningRate { get; }

    /// <summary>Optional per-image transforms after the dataset reader, never applied to validation or prediction.</summary>
    public ImageAugmentation Augmentation { get; init; }

    /// <summary>Nonnegative decay per update, interpreted by the compiled optimizer.</summary>
    public float WeightDecay
    {
        get;
        init
        {
            if (value < 0 || !float.IsFinite(value))
            {
                throw new ArgumentOutOfRangeException(nameof(WeightDecay));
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
