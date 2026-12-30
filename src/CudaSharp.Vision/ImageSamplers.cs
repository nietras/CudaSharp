using System;
using System.Collections.Generic;

namespace CudaSharp.Vision;

/// <summary>One training draw, identified by its dataset index. Repeated draws have separate results.</summary>
/// <remarks>Loss and classification error come from the existing
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">training graph</see>.</remarks>
public readonly record struct ImageSample(int Index, int Label, float Loss, bool Misclassified)
{
}

/// <summary>Edits a seeded shuffle of the dataset in place and returns the number of entries to
/// train from the front, from one to the dataset size. Indices may repeat. Previous contains the
/// prior epoch's draws in training order, empty on the first epoch of each fit.</summary>
/// <remarks>Use only the supplied random stream. UpdatesPerEpoch is the full dataset capacity
/// before selection. Grouped datasets collect selected draws by group for efficient reads. See
/// <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
public delegate int ImageSampler(EpochContext epoch, Random random, ReadOnlySpan<ImageSample> previous, Span<int> order);

/// <summary>Training-only sample selection policies for <see cref="ImageFitOptions.Sampler"/>.</summary>
/// <remarks>Policies operate on indices, not pixels, before filling the
/// <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory">pinned batches</see>.</remarks>
public static class ImageSamplers
{
    /// <summary>Takes a shuffled prefix without replacement each epoch. Uniform over subsets
    /// unless <see cref="ImageFitOptions.GroupLocalSampling"/> is enabled for grouped data.</summary>
    public static ImageSampler Subset(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        return (_, _, _, order) =>
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(count, order.Length);
            return count;
        };
    }

    /// <summary>Gives each represented class an equal number of draws (within one), cycling
    /// through shuffled members before repeating any. Labels are in dataset index order.</summary>
    public static ImageSampler Balanced(ReadOnlySpan<int> labels, int? samplesPerEpoch = null)
    {
        ArgumentOutOfRangeException.ThrowIfZero(labels.Length, nameof(labels));
        var classes = new Dictionary<int, List<int>>();
        for (var i = 0; i < labels.Length; ++i)
        {
            var label = labels[i];
            ArgumentOutOfRangeException.ThrowIfNegative(label, nameof(labels));
            if (!classes.TryGetValue(label, out var members))
            {
                members = [];
                classes.Add(label, members);
            }
            members.Add(i);
        }
        var count = labels.Length;
        var budget = Budget(samplesPerEpoch, count);
        var groups = new int[classes.Count][];
        var index = 0;
        foreach (var members in classes.Values)
        {
            groups[index++] = members.ToArray();
        }
        return (_, random, _, order) =>
        {
            CheckCount(count, order);
            var buckets = groups.AsSpan().ToArray();
            random.Shuffle(buckets);
            var start = 0;
            for (var i = 0; i < buckets.Length; ++i)
            {
                var members = buckets[i].AsSpan().ToArray();
                random.Shuffle(members);
                var draws = budget / buckets.Length + (i < budget % buckets.Length ? 1 : 0);
                for (var j = 0; j < draws; ++j)
                {
                    order[start++] = members[j % members.Length];
                }
            }
            random.Shuffle(order[..budget]);
            return budget;
        };
    }

    /// <summary>Draws with replacement in proportion to nonnegative weights in dataset index order.
    /// Zero-weight samples are excluded. Weights need not sum to one.</summary>
    public static ImageSampler Weighted(ReadOnlySpan<float> weights, int? samplesPerEpoch = null)
    {
        var cumulative = new double[weights.Length];
        double total = 0;
        for (var i = 0; i < weights.Length; ++i)
        {
            var weight = weights[i];
            if (!(weight >= 0 && float.IsFinite(weight)))
            {
                throw new ArgumentOutOfRangeException(nameof(weights));
            }
            cumulative[i] = total += weight;
        }
        ArgumentOutOfRangeException.ThrowIfZero(total, nameof(weights));
        var budget = Budget(samplesPerEpoch, weights.Length);
        return (_, random, _, order) =>
        {
            CheckCount(cumulative.Length, order);
            foreach (ref var sample in order[..budget])
            {
                var draw = Math.Min(random.NextDouble() * total, Math.BitDecrement(total));
                var lo = 0;
                var hi = cumulative.Length;
                while (lo < hi)
                {
                    var mid = lo + (hi - lo) / 2;
                    if (cumulative[mid] <= draw)
                    {
                        lo = mid + 1;
                    }
                    else
                    {
                        hi = mid;
                    }
                }
                sample = lo;
            }
            return budget;
        };
    }

    /// <summary>After a shuffled first epoch, replace a fraction of the next subset with
    /// hard examples. For each replacement draw random candidates from the previous epoch with
    /// replacement and replay the one with highest loss. The rest retain the fresh shuffle.</summary>
    public static ImageSampler ReplayHard(double fraction = 0.2, int candidates = 4, int? samplesPerEpoch = null)
    {
        if (!(fraction > 0 && fraction < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(fraction));
        }
        ArgumentOutOfRangeException.ThrowIfLessThan(candidates, 2);
        return (_, random, previous, order) =>
        {
            var budget = Budget(samplesPerEpoch, order.Length);
            if (previous.IsEmpty)
            {
                return budget;
            }
            var count = (int)(budget * fraction);
            for (var i = 0; i < count; ++i)
            {
                var best = previous[random.Next(previous.Length)];
                for (var j = 1; j < candidates; ++j)
                {
                    var candidate = previous[random.Next(previous.Length)];
                    if (candidate.Loss > best.Loss)
                    {
                        best = candidate;
                    }
                }
                order[i] = best.Index;
            }
            random.Shuffle(order[..budget]);
            return budget;
        };
    }

    static int Budget(int? samplesPerEpoch, int count)
    {
        var budget = samplesPerEpoch ?? count;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(budget, nameof(samplesPerEpoch));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(budget, count, nameof(samplesPerEpoch));
        return budget;
    }

    static void CheckCount(int count, Span<int> order)
    {
        if (order.Length != count)
        {
            throw new ArgumentException("Provide one value per training sample.", nameof(order));
        }
    }
}
