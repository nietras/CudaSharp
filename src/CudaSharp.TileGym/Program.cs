using System.Diagnostics;
using System.IO;
using System.Linq;
using CudaSharp.Tester;

var device = 0;
var options = new TileGymOptions();
var matmul = options.Matmul;
var output = Path.Combine(AppContext.BaseDirectory, "tilegym-results");
string? filter = null;
var list = false;
var tuningChecks = false;
var enableAutotuning = true;
var traceCompilation = false;
for (var i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--device": device = int.Parse(GetValue(args, ref i)); break;
        case "--elements": options = options with { Elements = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-size": matmul = matmul with { Size = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-warmup": matmul = matmul with { Warmup = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-iterations": matmul = matmul with { Iterations = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-tile-m": matmul = matmul with { TileM = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-tile-n": matmul = matmul with { TileN = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-tile-k": matmul = matmul with { TileK = int.Parse(GetValue(args, ref i)) }; break;
        case "--matmul-occupancy": matmul = matmul with { Occupancy = int.Parse(GetValue(args, ref i)) }; break;
        case "--skip-matmul-validation": matmul = matmul with { SkipValidation = true }; break;
        case "--output": output = GetValue(args, ref i); break;
        case "--filter": filter = GetValue(args, ref i); break;
        case "--list": list = true; break;
        case "--tuning-checks": tuningChecks = true; break;
        case "--no-autotune": enableAutotuning = false; break;
        case "--trace-compilation": traceCompilation = true; break;
        default: throw new ArgumentException($"Unknown option '{args[i]}'.");
    }
}
matmul.Validate();
options = options with { Matmul = matmul };

static string GetValue(string[] args, ref int index)
{
    var option = args[index];
    if (index + 1 >= args.Length || args[index + 1].StartsWith("--", StringComparison.Ordinal))
    {
        throw new ArgumentException($"Option '{option}' requires a value.");
    }
    return args[++index];
}

if (tuningChecks)
{
    TileGymTuningChecks.Run();
    Console.WriteLine("TileGym tuning checks passed.");
    return;
}

if (list)
{
    foreach (var scenario in TileGymCatalog.Scenarios)
    {
        Console.WriteLine(scenario.Family);
    }

    return;
}

using var compilationTrace = traceCompilation ? new ConsoleTraceListener() : null;
if (compilationTrace is not null)
{
    Trace.Listeners.Add(compilationTrace);
}
Console.WriteLine($"Initializing CUDA device {device}...");
using var runtime = new TileGymRuntime(device) { EnableAutotuning = enableAutotuning };
runtime.Kernels.ProgressOutput = Console.Out;
Console.WriteLine($"CUDA Tile C++ SM {runtime.Architecture}");
output = Path.GetFullPath(output);
Console.WriteLine($"Reports: {output}");
var benchmarks = TileGymCatalog.Select(filter).SelectMany(s => s.Create(runtime, options)).ToArray();
if (benchmarks.Length == 0)
{
    throw new ArgumentException($"No TileGym scenario family matches '{filter}'.", nameof(filter));
}

// The driver serializes cuModuleLoadData (TileIR JIT); concurrent loads only add contention and memory.
var precompile = runtime.Precompile(benchmarks);
precompile.WriteTo(Console.Out);
precompile.Write(output);
var report = new TileGymReport();
foreach (var benchmark in benchmarks)
{
    var kernelNames = benchmark.Kernels.Select(static kernel => kernel.Name);
    var benchmarkName = string.Join(", ", kernelNames);
    Console.WriteLine($"Running {benchmarkName}...");
    benchmark.Run(runtime, report);
}

report.Write(output);
var reportMarkdown = report.ToMarkdown();
Console.WriteLine(reportMarkdown);
Console.WriteLine($"Reports: {output}");
