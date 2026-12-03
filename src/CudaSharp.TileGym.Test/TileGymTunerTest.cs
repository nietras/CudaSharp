using CudaSharp.Tester;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.TileGym.Test;

/// <summary>Tests TileGym candidate selection and timing behavior without requiring a CUDA device.</summary>
/// <seealso href="https://docs.nvidia.com/cuda/cutile-python/performance.html" />
[TestClass]
public class TileGymTunerTest
{
    /// <summary>Verifies candidate pruning, validation-only resets, and single-valid-candidate selection.</summary>
    /// <seealso href="https://docs.nvidia.com/cuda/cutile-python/performance.html" />
    [TestMethod]
    public void TileGymTunerTest_TuningChecks()
    {
        TileGymTuningChecks.Run();
    }
}
