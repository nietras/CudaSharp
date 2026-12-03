using System.Collections.Generic;
using System.Numerics;
using CudaSharp.TileGym;

namespace CudaSharp.Tester;

readonly record struct TileGymSoftmaxProblem(
    int Rows, int Columns, bool Online, bool Backward, bool Warps = false, int SmCount = 1) : ITileGymProblem
{
    public string TemplateArguments(TileGymCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        var blockSize = candidate.GetInt32("BlockSize");
        if (Backward)
        {
            return $"float, {blockSize}";
        }
        if (Online)
        {
            var onlineAlignedRows = Columns % (16 / sizeof(float)) == 0 ? 1 : 0;
            return $"float, {blockSize}, {onlineAlignedRows}, {Columns}";
        }

        var occupancy = candidate.GetInt32("Occupancy");
        var alignedRows = Columns % (16 / sizeof(float)) == 0 ? 1 : 0;
        var common = $"float, {blockSize}, 0, {alignedRows}, {occupancy}";
        if (Warps)
        {
            return $"{common}, {candidate.GetInt32("WorkerWarps")}, {Rows}, {Columns}";
        }
        return $"{common}, {Rows}, {Columns}";
    }

    public TileCppGrid Grid(TileGymCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        var blockSize = candidate.GetInt32("BlockSize");
        if (Rows <= 0 || Columns <= 0 || SmCount <= 0 || blockSize <= 0 ||
            !Online && blockSize < Columns)
        {
            throw new ArgumentOutOfRangeException(nameof(candidate));
        }
        if (Backward || Online)
        {
            return new TileCppGrid(checked((uint)Rows));
        }

        var occupancy = candidate.GetInt32("Occupancy");
        if (occupancy <= 0 || Warps && candidate.GetInt32("WorkerWarps") <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(candidate));
        }
        var programs = Math.Min((long)SmCount * occupancy, Rows);
        return new TileCppGrid(checked((uint)programs));
    }
}

static class TileGymSoftmaxCandidates
{
    public static IReadOnlyList<TileGymCandidate> For(TileGymSoftmaxProblem problem)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(problem.Columns);
        var candidates = new List<TileGymCandidate>();
        var minimumBlockSize = problem.Online ? 0 : checked((int)BitOperations.RoundUpToPowerOf2((uint)problem.Columns));
        var blockSizes = problem.Online
            ? new[] { 128, 256, 512 }
            : problem.Backward ? new[] { minimumBlockSize }
            : minimumBlockSize > 512 ? new[] { minimumBlockSize } : new[] { 128, 256, 512 };
        foreach (var blockSize in blockSizes)
        {
            if (!problem.Online && blockSize < minimumBlockSize)
            {
                continue;
            }
            if (!problem.Online && !problem.Backward && problem.Warps)
            {
                foreach (var workerWarps in new[] { 4, 8 })
                {
                    candidates.Add(new TileGymCandidate(
                    [
                        TileGymHyperparameter.Integer("BlockSize", blockSize),
                        TileGymHyperparameter.Integer("Occupancy", 4),
                        TileGymHyperparameter.Integer("WorkerWarps", workerWarps)
                    ]));
                }
            }
            else if (!problem.Online && !problem.Backward)
            {
                foreach (var occupancy in new[] { 2, 4, 6, 8 })
                {
                    candidates.Add(new TileGymCandidate(
                    [
                        TileGymHyperparameter.Integer("BlockSize", blockSize),
                        TileGymHyperparameter.Integer("Occupancy", occupancy)
                    ]));
                }
            }
            else
            {
                candidates.Add(new TileGymCandidate(
                [TileGymHyperparameter.Integer("BlockSize", blockSize)]));
            }
        }
        return candidates;
    }
}
