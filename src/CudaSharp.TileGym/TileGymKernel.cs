using System.Collections.Generic;
using CudaSharp.TileGym;
using static CudaSharp.nvcuda;

namespace CudaSharp.Tester;

/// <summary>Enqueues one launch of a loaded kernel variant on the runtime stream.</summary>
delegate void TileGymLaunch(CUfunction function, TileCppGrid grid);

/// <summary>Maps tuning candidates to template arguments and launch grids for one problem.</summary>
interface ITileGymProblem
{
    string TemplateArguments(TileGymCandidate candidate);
    TileCppGrid Grid(TileGymCandidate candidate);
}

/// <summary>Identifies one compiled CUDA Tile C++ kernel specialization.</summary>
sealed record TileGymKernelSpec(string Header, string Name, string TemplateArguments, string Signature)
{
    public string NameExpression => $"&{Name}<{TemplateArguments}>";
    public override string ToString() => $"{Name}<{TemplateArguments}>";
}

/// <summary>One launchable specialization of a kernel together with its grid and report label.</summary>
sealed record TileGymVariant(TileGymKernelSpec Spec, TileCppGrid Grid, string Label);

/// <summary>
/// Declares a kernel as data, so all specializations can be compiled and loaded before any launch. Fixed kernels
/// have a single variant; tuned kernels have one variant per valid candidate.
/// </summary>
sealed class TileGymKernel
{
    TileGymKernel(string name, IReadOnlyList<TileGymVariant> variants, IReadOnlyList<string> candidateRejections)
    {
        Name = name;
        Variants = variants;
        CandidateRejections = candidateRejections;
        var first = variants[0].Spec;
        Definition = new(first.Header, name, first.Signature);
    }

    public string Name { get; }
    public TileGymKernelDefinition Definition { get; }
    public IReadOnlyList<TileGymVariant> Variants { get; }
    public IReadOnlyList<string> CandidateRejections { get; }

    public static TileGymKernel Fixed(string header, string name, string templateArguments, string signature,
        TileCppGrid grid, string? label = null)
    {
        var spec = new TileGymKernelSpec(header, name, templateArguments, signature);
        return new(name, [new TileGymVariant(spec, grid, label ?? templateArguments)], []);
    }

    public static TileGymKernel Tuned<TProblem>(string header, string name, string signature,
        TProblem problem, IEnumerable<TileGymCandidate> candidates)
        where TProblem : ITileGymProblem
    {
        ArgumentNullException.ThrowIfNull(candidates);
        var variants = new List<TileGymVariant>();
        var rejections = new List<string>();
        foreach (var candidate in candidates)
        {
            var label = candidate.ToString();
            try
            {
                var templateArguments = problem.TemplateArguments(candidate);
                var spec = new TileGymKernelSpec(header, name, templateArguments, signature);
                var grid = problem.Grid(candidate);
                var variant = new TileGymVariant(spec, grid, label);
                variants.Add(variant);
            }
            catch (Exception ex) when (ex is ArgumentException or OverflowException)
            {
                // Exclude candidates invalid for this problem shape, but keep the reason for tuning reports.
                rejections.Add($"{label}: {ex.Message}");
            }
        }
        if (variants.Count == 0)
        {
            throw new ArgumentException($"No candidate is valid for {name}.", nameof(candidates));
        }
        return new(name, variants, rejections.AsReadOnly());
    }
}

/// <summary>Declares the kernels a benchmark needs and how to run it once they are compiled and loaded.</summary>
sealed record TileGymBenchmark(IReadOnlyList<TileGymKernel> Kernels, Action<TileGymRuntime, TileGymReport> Run)
{
    public TileGymBenchmark(TileGymKernel kernel, Action<TileGymRuntime, TileGymReport> run)
        : this([kernel], run) { }
}
