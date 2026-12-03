using System;
using System.Diagnostics;
using System.IO;
using CudaSharp.Tester;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CudaSharp.TileGym.Test;

[TestClass]
public class TileGymValidationTest
{
    [TestMethod]
    public void MatmulSizeIsValidatedBeforeAllocation()
    {
        Assert.AreEqual(64 * 64, new TileGymMatmulOptions().Validate());
        Assert.AreEqual(46340 * 46340, new TileGymMatmulOptions(Size: 46340).Validate());
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new TileGymMatmulOptions(Size: 0).Validate());
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new TileGymMatmulOptions(Size: 46341).Validate());
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            new TileGymMatmulOptions(Size: 65537, SkipValidation: true).Validate());
    }

    [TestMethod]
    public void MeasurementOptionsRequireValidPairedCounts()
    {
        new TileGymMeasureOptions().Validate();
        new TileGymMeasureOptions(1, 2).Validate();
        new TileGymMeasureOptions(SingleLaunch: true).Validate();
        Assert.ThrowsExactly<ArgumentException>(() => new TileGymMeasureOptions(Warmup: 1).Validate());
        Assert.ThrowsExactly<ArgumentException>(() => new TileGymMeasureOptions(Iterations: 1).Validate());
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new TileGymMeasureOptions(0, 1).Validate());
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new TileGymMeasureOptions(1, -1).Validate());
        Assert.ThrowsExactly<ArgumentException>(() => new TileGymMeasureOptions(1, 1, true).Validate());
        Assert.ThrowsExactly<ArgumentException>(() => new TileGymMatmulOptions(Warmup: 1).Validate());
    }

    [TestMethod]
    public void CommandLineRejectsUnknownMissingAndInvalidOptions()
    {
        AssertCommandLineError("Unknown option '--no-autotnu'", "--list", "--no-autotnu");
        AssertCommandLineError("Option '--output' requires a value", "--list", "--output");
        AssertCommandLineError("Option '--output' requires a value", "--output", "--list");
        AssertCommandLineError("matrix element count exceeds", "--list", "--matmul-size", "65537",
            "--skip-matmul-validation");
        AssertCommandLineError("must be supplied together", "--list", "--matmul-warmup", "1");
        AssertCommandLineError("must be supplied together", "--list", "--matmul-iterations", "-1");
        AssertCommandLineError("warmup", "--list", "--matmul-warmup", "0", "--matmul-iterations", "2");
        var valid = RunCommandLine("--list", "--matmul-warmup", "1", "--matmul-iterations", "2");
        Assert.AreEqual(0, valid.ExitCode, valid.Error);
        Assert.Contains("matmul-bmm", valid.Output);
    }

    static void AssertCommandLineError(string message, params string[] arguments)
    {
        var result = RunCommandLine(arguments);
        Assert.AreNotEqual(0, result.ExitCode);
        Assert.Contains(message, result.Error);
        Assert.DoesNotContain("Initializing CUDA", result.Output);
    }

    static (int ExitCode, string Output, string Error) RunCommandLine(params string[] arguments)
    {
        var name = OperatingSystem.IsWindows() ? "CudaSharp.TileGym.exe" : "CudaSharp.TileGym";
        var executable = Path.Combine(AppContext.BaseDirectory, name);
        var startInfo = new ProcessStartInfo(executable)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (var argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }
        using var process = Process.Start(startInfo) ?? throw new InvalidOperationException("Failed to start TileGym.");
        var output = process.StandardOutput.ReadToEndAsync();
        var error = process.StandardError.ReadToEndAsync();
        process.WaitForExit();
        return (process.ExitCode, output.GetAwaiter().GetResult(), error.GetAwaiter().GetResult());
    }

    [TestMethod]
    public void CompilerRejectsUnsupportedHintsBeforeUsingNvrtc()
    {
        var compiler = new TileCppCompiler(120, installBundledHeaders: false);
        TileCppConfig[] configs =
        [
            new([], numCtas: 1),
            new([], occupancy: 1),
            new([], optimizationLevel: 2),
            new([], numWorkerWarps: 4)
        ];
        foreach (var config in configs)
        {
            var exception = Assert.ThrowsExactly<NotSupportedException>(() =>
                compiler.CompileToTileIr("", "test.cu", config));
            Assert.Contains("non-default configuration hints", exception.Message);
            Assert.ThrowsExactly<NotSupportedException>(() =>
                compiler.CompileKernel("", "test.cu", "&kernel", config));
            Assert.ThrowsExactly<NotSupportedException>(() =>
                compiler.CompileKernels("", "test.cu", ["&kernel"], config));
            using var kernel = new TileCppKernel(compiler, "", "test.cu", "kernel");
            Assert.ThrowsExactly<NotSupportedException>(() => kernel.Compile(config));
        }
    }
}
