using System;
using System.Collections.Generic;

namespace CudaSharp.Mnist;

public unsafe partial class Program
{
    public static readonly NetworkConfig ConfigV1 = new()
    {
        Name = "V1",
        CudaSource = CudaSourceV1,
        IsHalf = false,
        IsV7Based = false,
        UsesV1Initialization = true,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 3,
        Pool2OutSize = 5,
        HasFC1 = true,
        FC1Outputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.003f
    };

    public static readonly NetworkConfig ConfigTile = new()
    {
        Name = "TILE",
        CudaSource = CudaSourceTile,
        IsHalf = false,
        IsV7Based = false,
        UseCustomCudaSource = true,
        UsesTileKernels = true,
        UsesV1Initialization = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 3,
        Pool2OutSize = 5,
        HasFC1 = true,
        FC1Outputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.003f
    };

    public static readonly NetworkConfig ConfigV2 = new()
    {
        Name = "V2",
        CudaSource = CudaSourceV2,
        IsHalf = false,
        IsV7Based = false,
        Conv1FilterCount = 8,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = false,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.06f
    };

    public static readonly NetworkConfig ConfigV3 = new()
    {
        Name = "V3",
        CudaSource = CudaSourceV3,
        IsHalf = true,
        IsV7Based = false,
        Conv1FilterCount = 8,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = false,
        BatchSize = 128,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.05f
    };

    public static readonly NetworkConfig ConfigV4 = new()
    {
        Name = "V4",
        CudaSource = CudaSourceV4,
        IsHalf = false,
        IsV7Based = false,
        UsesV1Initialization = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 3,
        Pool2OutSize = 5,
        HasFC1 = true,
        FC1Outputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.003f
    };

    public static readonly NetworkConfig ConfigV5 = new()
    {
        Name = "V5",
        CudaSource = CudaSourceV5,
        IsHalf = false,
        IsV7Based = false,
        BatchSize = 128,
        Conv1FilterCount = 1,
        Conv1FilterSize = 1,
        Conv2FilterCount = 1,
        Conv2FilterSize = 1,
        Pool2OutSize = 1,
        HasFC1 = true,
        FC1Outputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.009f
    };

    public static readonly NetworkConfig ConfigV6 = new()
    {
        Name = "V6",
        CudaSource = CudaSourceV6,
        IsHalf = true,
        IsV7Based = false,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 32,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = false,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.007f
    };

    public static readonly NetworkConfig ConfigV7 = new()
    {
        Name = "V7",
        CudaSource = CudaSourceV7,
        IsHalf = true,
        IsV7Based = true,
        UseCustomCudaSource = true,
        BatchSize = 256,
        Conv1FilterCount = 8,
        Conv1FilterSize = 3,
        Conv2FilterCount = 16,
        Conv2FilterSize = 3,
        Pool2OutSize = 5,
        HasFC1 = false,
        BatchesPerEpoch = 200,
        TotalSteps = 200,
        MaxLR = 0.006f
    };

    public static readonly NetworkConfig ConfigV8 = new()
    {
        Name = "V8",
        CudaSource = CudaSourceV8,
        IsHalf = true,
        IsV7Based = true,
        UseCustomCudaSource = true,
        FC1ForwardKernelName = "pool2_forward",
        FC1BackwardKernelName = "pool2_backward",
        FC1BackwardWeightsKernelName = "fc1_backward",
        UsesPooledConv2AsFc1Input = true,
        FC1OutputElementsOverride = 784,
        FC2InputsOverride = 784,
        RequiresIntermediateGradBuffer = true,
        UseCustomEvaluationPath = true,
        BatchSize = 256,
        Conv1FilterCount = 16,
        Conv1FilterSize = 3,
        Conv2FilterCount = 16,
        Conv2FilterSize = 3,
        Pool2OutSize = 7,
        HasFC1 = true,
        FC1Outputs = 16,
        FC1Inputs = 144,
        BatchesPerEpoch = 200,
        TotalSteps = 200,
        MaxLR = 0.006f
    };

    public static readonly NetworkConfig ConfigV9 = new()
    {
        Name = "V9",
        CudaSource = CudaSourceV9,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 256,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 200,
        TotalSteps = 200,
        MaxLR = 0.006f
    };

    public static readonly NetworkConfig ConfigV10 = new()
    {
        Name = "V10",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 256,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 200,
        TotalSteps = 200,
        MaxLR = 0.006f
    };

    public static readonly NetworkConfig ConfigV11 = new()
    {
        Name = "V11",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.014f
    };

    public static readonly NetworkConfig ConfigV12 = new()
    {
        Name = "V12",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.016f
    };

    public static readonly NetworkConfig ConfigV13 = new()
    {
        Name = "V13",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.010f
    };

    public static readonly NetworkConfig ConfigV14 = new()
    {
        Name = "V14",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.025f
    };

    public static readonly NetworkConfig ConfigV20 = new()
    {
        Name = "V20",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.005f,
        ActivationType = "SILU"
    };

    public static readonly NetworkConfig ConfigV21 = new()
    {
        Name = "V21",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 2,
        Conv2FilterCount = 16,
        Conv2FilterSize = 2,
        Pool2OutSize = 6,
        HasFC1 = true,
        FC1Outputs = 128,
        FC1Inputs = 576,
        BatchesPerEpoch = 400,
        TotalSteps = 600,
        MaxLR = 0.018f
    };

    public static readonly NetworkConfig ConfigV22 = new()
    {
        Name = "V22",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 8,
        Conv1FilterSize = 4,
        Conv2FilterCount = 16,
        Conv2FilterSize = 4,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.014f
    };

    public static readonly NetworkConfig ConfigV23 = new()
    {
        Name = "V23",
        CudaSource = CudaSourceV23,
        UseCustomCudaSource = true,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 128,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.014f
    };

    /// <summary>V24: Wider Conv2 (32 filters), longer training for higher accuracy.</summary>
    public static readonly NetworkConfig ConfigV24 = new()
    {
        Name = "V24",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 32,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 512,
        BatchesPerEpoch = 400,
        TotalSteps = 500,
        MaxLR = 0.018f
    };

    /// <summary>V25: 16/32 filters with 3x3 Conv2, wider FC1 for strong accuracy.</summary>
    public static readonly NetworkConfig ConfigV25 = new()
    {
        Name = "V25",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 32,
        Conv2FilterSize = 3,
        Pool2OutSize = 5,
        HasFC1 = true,
        FC1Outputs = 256,
        FC1Inputs = 800,
        BatchesPerEpoch = 400,
        TotalSteps = 500,
        MaxLR = 0.016f
    };

    /// <summary>V30: SOTA LeNet-5 + AdamW weight decay + maximum steps for peak accuracy.</summary>
    public static readonly NetworkConfig ConfigV30 = new()
    {
        Name = "V30",
        CudaSource = CudaSourceV10,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 6,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 120,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 800,
        MaxLR = 0.025f,
        HasWeightDecay = true,
        WeightDecayRate = 0.005f
    };

    public static readonly NetworkConfig ConfigFP4 = new()
    {
        Name = "FP4",
        CudaSource = CudaSourceFP4,
        UseCustomCudaSource = false,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 128,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.015f
    };

    public static readonly NetworkConfig ConfigCELM = new()
    {
        Name = "CELM",
        CudaSource = CudaSourceCELM,
        UseCustomCudaSource = true,
        IsHalf = true,
        IsV7Based = true,
        BatchSize = 128,
        Conv1FilterCount = 16,
        Conv1FilterSize = 5,
        Conv2FilterCount = 16,
        Conv2FilterSize = 5,
        Pool2OutSize = 4,
        HasFC1 = true,
        FC1Outputs = 4000,
        FC1Inputs = 256,
        BatchesPerEpoch = 400,
        TotalSteps = 400,
        MaxLR = 0.5f
    };

    public static readonly IReadOnlyList<NetworkConfig> OrderedNetworkConfigs =
    [
        ConfigV1,
        ConfigTile,
        ConfigV2,
        ConfigV3,
        ConfigV4,
        ConfigV5,
        ConfigV6,
        ConfigV7,
        ConfigV8,
        ConfigV9,
        ConfigV10,
        ConfigV11,
        ConfigV12,
        ConfigV13,
        ConfigV14,
        ConfigV20,
        ConfigV21,
        ConfigV22,
        // ConfigV23 excluded: WMMA tensor-core FC1 requires incompatible block launch dims
        ConfigV24,
        ConfigV25,
        ConfigV30,
        ConfigFP4,
        ConfigCELM
    ];

    public static readonly IReadOnlyDictionary<string, NetworkConfig> NetworkConfigs = CreateNetworkConfigs();

    static IReadOnlyDictionary<string, NetworkConfig> CreateNetworkConfigs()
    {
        var configs = new Dictionary<string, NetworkConfig>(OrderedNetworkConfigs.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var config in OrderedNetworkConfigs)
        {
            configs.Add(config.Name, config);
        }
        return configs;
    }
}
