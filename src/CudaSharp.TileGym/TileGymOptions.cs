namespace CudaSharp.Tester;

sealed record TileGymMatmulOptions(int Size = 64, int? Warmup = null, int? Iterations = null,
    int? TileM = null, int? TileN = null, int? TileK = null, int? Occupancy = null, bool SkipValidation = false)
{
    public bool IsDefault => this == new TileGymMatmulOptions();

    public int Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(Size);
        if (Size > int.MaxValue / Size)
        {
            throw new ArgumentOutOfRangeException(nameof(Size), Size, "The matrix element count exceeds Int32.MaxValue.");
        }
        new TileGymMeasureOptions(Warmup, Iterations).Validate();
        return checked(Size * Size);
    }
}

sealed record TileGymOptions(int Elements = 1 << 20, TileGymMatmulOptions? Matmul = null)
{
    public TileGymMatmulOptions Matmul { get; init; } = Matmul ?? new();
}
