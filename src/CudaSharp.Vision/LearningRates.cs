using System;

namespace CudaSharp.Vision;

/// <summary>Learning-rate schedules indexed by completed optimizer updates. Schedules are stateless:
/// restoring a <see cref="VisionTrainer"/> checkpoint also restores the position in an existing schedule.</summary>
/// <remarks>Rates can change between replays of the same
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graph</see>.</remarks>
public static class LearningRates
{
    /// <summary>Linearly warms up from a fraction of the peak, then decays to the final fraction and holds.
    /// Set <paramref name="warmupFraction"/> to zero for plain cosine decay. A one-update schedule uses
    /// the initial rate once and then holds the final rate.</summary>
    public static Func<int, float> WarmupCosine(float peakRate, int updates, int firstUpdate = 0,
        float warmupFraction = 0.1f, float startFactor = 0.1f, float endFactor = 0.01f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(updates);
        ArgumentOutOfRangeException.ThrowIfNegative(firstUpdate);
        CheckRate(peakRate, nameof(peakRate));
        if (!(warmupFraction >= 0 && warmupFraction < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(warmupFraction));
        }
        if (!(startFactor <= 1 && peakRate * startFactor > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(startFactor));
        }
        if (!(endFactor <= 1 && peakRate * endFactor > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(endFactor));
        }
        var intervals = Math.Max(1, updates - 1);
        // A warmup shorter than one interval only samples t = 0. Bound its slope to avoid infinity.
        var slope = (1 - startFactor) / Math.Max(warmupFraction, 1f / intervals);
        return Rate;

        float Rate(int update)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(update, firstUpdate);
            var elapsed = update - firstUpdate;
            if (elapsed >= intervals)
            {
                return peakRate * endFactor;
            }
            var t = (float)elapsed / intervals;
            if (t < warmupFraction)
            {
                return peakRate * (startFactor + slope * t);
            }
            var phase = MathF.PI * (t - warmupFraction) / (1 - warmupFraction);
            return peakRate * (endFactor + 0.5f * (1 - endFactor) * (1 + MathF.Cos(phase)));
        }
    }

    /// <summary>Applies absolute rates starting at the specified updates, in strictly increasing order.
    /// For example, <c>Piecewise(0.1f, (500, 0.01f))</c> changes rate after 500 updates.</summary>
    public static Func<int, float> Piecewise(float initialRate, params ReadOnlySpan<(int Update, float Rate)> changes)
    {
        CheckRate(initialRate, nameof(initialRate));
        var previous = 0;
        foreach (var (update, rate) in changes)
        {
            ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(update, previous, nameof(changes));
            CheckRate(rate, nameof(changes));
            previous = update;
        }
        var steps = changes.ToArray();
        return update =>
        {
            ArgumentOutOfRangeException.ThrowIfNegative(update);
            var rate = initialRate;
            foreach (var step in steps)
            {
                if (update < step.Update)
                {
                    break;
                }
                rate = step.Rate;
            }
            return rate;
        };
    }

    internal static void CheckRate(float rate, string name)
    {
        if (!(rate > 0 && float.IsFinite(rate)))
        {
            throw new ArgumentOutOfRangeException(name);
        }
    }
}
