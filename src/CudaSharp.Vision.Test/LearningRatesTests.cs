using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.Vision.Test;

/// <summary>Checks update-indexed schedules without requiring a device.</summary>
[TestClass]
public sealed class LearningRatesTests
{
    /// <summary>Small rounding differences during warmup change the reference MNIST training trajectory.</summary>
    [TestMethod]
    public void DefaultSchedulePreservesMnistUpdateRates()
    {
        const int updates = 60000 / 160;
        const float peak = 0.012f;
        var rate = LearningRates.WarmupCosine(peak, updates);
        for (var i = 0; i < updates; ++i)
        {
            var t = (float)i / (updates - 1);
            var expected = peak * (t < 0.1f ? 0.1f + 9 * t :
                0.01f + 0.495f * (1 + MathF.Cos(MathF.PI * (t - 0.1f) / 0.9f)));
            Assert.AreEqual(expected, rate(i), $"Update {i}");
        }
    }

    /// <summary>Exercises the exact warmup boundary, cosine midpoint, terminal rate and nonzero start.</summary>
    [TestMethod]
    public void CosineUsesAbsoluteOptimizerUpdates()
    {
        var rate = LearningRates.WarmupCosine(1, updates: 9, firstUpdate: 10,
            warmupFraction: 0.25f, startFactor: 0.2f, endFactor: 0.02f);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => rate(9));
        Assert.AreEqual(0.2f, rate(10), 1e-6f);
        Assert.AreEqual(0.6f, rate(11), 1e-6f);
        Assert.AreEqual(1f, rate(12), 1e-6f);
        Assert.AreEqual(0.51f, rate(15), 1e-6f);
        Assert.AreEqual(0.02f, rate(18), 1e-6f);
        Assert.AreEqual(0.02f, rate(100), 1e-6f);
        var noWarmup = LearningRates.WarmupCosine(0.1f, updates: 10, warmupFraction: 0);
        Assert.AreEqual(0.1f, noWarmup(0));
    }

    /// <summary>A one-batch run must still produce a finite first rate before holding its final rate.</summary>
    [TestMethod]
    public void SingleUpdateAndTinyWarmupStayFinite()
    {
        var rate = LearningRates.WarmupCosine(1, updates: 1, warmupFraction: float.Epsilon);
        Assert.AreEqual(0.1f, rate(0));
        Assert.AreEqual(0.01f, rate(1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => LearningRates.WarmupCosine(1, 2, warmupFraction: 1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => LearningRates.WarmupCosine(1, 2, endFactor: float.NaN));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => LearningRates.WarmupCosine(1, 2, startFactor: 0));
    }

    /// <summary>Replaying an earlier update must not depend on a mutable schedule cursor.</summary>
    [TestMethod]
    public void PiecewiseCanRewindAfterRestore()
    {
        var rate = LearningRates.Piecewise(0.1f, (2, 0.02f), (8, 0.005f));
        Assert.AreEqual(0.005f, rate(8));
        Assert.AreEqual(0.1f, rate(1));
        Assert.AreEqual(0.02f, rate(2));
        Assert.AreEqual(0.02f, rate(7));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => LearningRates.Piecewise(1, (3, 1), (3, 2)));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => LearningRates.Piecewise(1, (2, float.NaN)));
    }
}
