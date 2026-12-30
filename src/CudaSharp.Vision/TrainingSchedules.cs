using System;

namespace CudaSharp.Vision;

/// <summary>Parameters for one optimizer update. Null momentum uses the optimizer's configured
/// SGD momentum or AdamW first-moment decay (beta1). Learning rate must be positive, decay
/// nonnegative and momentum in [0, 1), strictly positive for Nesterov.</summary>
/// <remarks>Passed as data to a captured
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">CUDA graph</see>.</remarks>
public readonly record struct TrainingParameters(float LearningRate, float WeightDecay = 0, double? Momentum = null)
{
    internal static void CheckDecay(float weightDecay)
    {
        if (!(weightDecay >= 0 && float.IsFinite(weightDecay)))
        {
            throw new ArgumentOutOfRangeException(nameof(weightDecay));
        }
    }
}

/// <summary>Schedules indexed by the absolute number of completed optimizer updates.</summary>
/// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
public static class TrainingSchedules
{
    /// <summary>Cosine rise from peak / 25 to peak, then cosine decay to the initial rate / 10,000
    /// by default. Momentum moves inversely. Disable cycling to retain the optimizer's momentum.</summary>
    /// <remarks>The nearest interior update is the peak. One or two updates sample only the initial
    /// or initial and final values. The final values are held after the cycle. Reuse the original
    /// schedule across checkpoint restores. Enable velocity when compiling SGD or set
    /// <paramref name="cycleMomentum"/> to false.</remarks>
    public static Func<int, TrainingParameters> OneCycle(float peakRate, int updates, int firstUpdate = 0,
        double warmupFraction = 0.3, double divFactor = 25, double finalDivFactor = 10_000,
        bool cycleMomentum = true, double minMomentum = 0.85, double maxMomentum = 0.95,
        float weightDecay = 0)
    {
        LearningRates.CheckRate(peakRate, nameof(peakRate));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(updates);
        ArgumentOutOfRangeException.ThrowIfNegative(firstUpdate);
        if (!(warmupFraction > 0 && warmupFraction < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(warmupFraction));
        }
        if (!(divFactor >= 1 && (float)(peakRate / divFactor) > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(divFactor));
        }
        var initial = (float)(peakRate / divFactor);
        if (!(finalDivFactor >= 1 && (float)(initial / finalDivFactor) > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(finalDivFactor));
        }
        if (!(minMomentum >= 0 && minMomentum < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minMomentum));
        }
        if (!(maxMomentum >= minMomentum && maxMomentum < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(maxMomentum));
        }
        TrainingParameters.CheckDecay(weightDecay);
        var final = (float)(initial / finalDivFactor);
        var last = Math.Max(1, updates - 1);
        var peak = Math.Clamp((int)Math.Round(warmupFraction * last), 1, Math.Max(1, last - 1));
        return At;

        TrainingParameters At(int update)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(update, firstUpdate);
            var i = update - firstUpdate;
            if (i == 0 || i >= last)
            {
                return new(i == 0 ? initial : final, weightDecay, cycleMomentum ? maxMomentum : null);
            }
            if (i == peak)
            {
                return new(peakRate, weightDecay, cycleMomentum ? minMomentum : null);
            }
            var rising = i < peak;
            var t = rising ? (double)i / peak : (double)(last - i) / (last - peak);
            var blend = 0.5 * (1 - Math.Cos(Math.PI * t));
            var low = rising ? initial : final;
            var rate = double.Lerp(low, peakRate, blend);
            var momentum = cycleMomentum ? double.Lerp(maxMomentum, minMomentum, blend) : (double?)null;
            return new((float)rate, weightDecay, momentum);
        }
    }
}
