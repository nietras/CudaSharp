using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using static CudaSharp.nvcuda;
using static CudaSharp.nvrtc;

namespace CudaSharp.TileGym.Test;

static class TileGymTestPrerequisites
{
    public static void RequireNvrtc()
    {
        try
        {
            nvrtcVersion(out var major, out var minor).Ok();
            if (major < 13 || major == 13 && minor < 3)
            {
                Assert.Inconclusive($"CUDA Tile C++ requires NVRTC 13.3 or later; found {major}.{minor}.");
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            Assert.Inconclusive($"CUDA Tile C++ NVRTC components are unavailable: {ex.Message}");
        }
    }

    public static void RequireDevice()
    {
        try
        {
            var result = CuInit.TryEnsureInit();
            if (result is CUresult.CUDA_ERROR_NO_DEVICE or CUresult.CUDA_ERROR_SYSTEM_DRIVER_MISMATCH)
            {
                Assert.Inconclusive($"CUDA device is unavailable: {result}.");
            }
            result.Ok();
            cuDeviceGetCount(out var count).Ok();
            if (count == 0)
            {
                Assert.Inconclusive("No CUDA device is available.");
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            Assert.Inconclusive($"CUDA driver components are unavailable: {ex.Message}");
        }
    }
}
