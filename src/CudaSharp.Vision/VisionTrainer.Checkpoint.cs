using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using static CudaSharp.nvcuda;

namespace CudaSharp.Vision;

public sealed partial class VisionTrainer
{
    /// <summary>Saves parameters, normalization statistics, optimizer state including scheduled AdamW
    /// bias correction, update count and training seed. The caller owns the schedule.</summary>
    public void Save(Stream destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        using var writer = new BinaryWriter(destination, Encoding.UTF8, leaveOpen: true);
        var version = _beta1Product.HasValue ? ScheduledVersion : FixedVersion;
        writer.Write(version);
        writer.Write(Description(version));
        writer.Write(Updates);
        writer.Write(Seed);
        if (_beta1Product is double product)
        {
            writer.Write(product);
        }
        var buffer = new float[Math.Max(ParameterCount, 2 * _plan.StatCount)];
        Write(_parameters, ParameterCount);
        for (var i = 0; i < Optimizer.StateBuffers; ++i)
        {
            Write(Offset(_optimizerState, i * ParameterCount), ParameterCount);
        }
        Write(_stats, 2 * _plan.StatCount);

        void Write(CUdeviceptr ptr, int size)
        {
            var values = buffer.AsSpan(0, size);
            Download(ptr, values);
            writer.Write(MemoryMarshal.AsBytes(values));
        }
    }

    /// <summary>Restores a matching logical graph, objective and optimizer. Capacity, device, fusion and
    /// precision may differ. Reuse the same precision for bitwise continuation.</summary>
    public void Restore(Stream source)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(source);
        using var reader = new BinaryReader(source, Encoding.UTF8, leaveOpen: true);
        var version = reader.ReadString();
        var scheduled = version == ScheduledVersion && Optimizer is AdamW;
        if (!scheduled && version != FixedVersion)
        {
            throw new InvalidDataException("Checkpoint optimizer or format does not match.");
        }
        var description = Description(version);
        if (!reader.ReadBytes(description.Length).AsSpan().SequenceEqual(description))
        {
            throw new InvalidDataException("Checkpoint architecture, objective, optimizer or format does not match.");
        }
        var updates = reader.ReadInt32();
        var seed = reader.ReadInt32();
        double? product = scheduled ? reader.ReadDouble() : null;
        if (product is double value && (!(value >= 0 && value < 1) || updates == 0))
        {
            throw new InvalidDataException("Invalid AdamW first-moment product.");
        }
        var state = new float[StateSize];
        source.ReadExactly(MemoryMarshal.AsBytes(state.AsSpan()));
        RestoreState(state, updates, seed, product);
    }

    int StateSize => checked(ParameterCount + OptimizerStateSize + 2 * _plan.StatCount);

    void DownloadState(Span<float> state)
    {
        Download(_parameters, state[..ParameterCount]);
        Download(_optimizerState, state.Slice(ParameterCount, OptimizerStateSize));
        Download(_stats, state[(ParameterCount + OptimizerStateSize)..]);
    }

    void RestoreState(float[] state, int updates, int seed, double? product)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (updates < 0 || Array.Exists(state, x => !float.IsFinite(x)))
        {
            throw new InvalidDataException("Invalid optimizer step or non-finite checkpoint data.");
        }
        cuCtxPushCurrent(_context).Ok();
        try
        {
            Upload(_parameters, state.AsSpan(0, ParameterCount));
            Upload(_optimizerState, state.AsSpan(ParameterCount, OptimizerStateSize));
            Upload(_stats, state.AsSpan(ParameterCount + OptimizerStateSize));
            Updates = updates;
            Seed = seed;
            _beta1Product = product;
        }
        finally
        {
            cuCtxPopCurrent(out _).Ok();
        }
    }

    const string DefaultAdam = "CudaSharp.Vision/1";
    const string ScheduledAdam = "CudaSharp.Vision/3";
    const string CustomNormalization = "CudaSharp.Vision/4";
    const string ScheduledCustomNormalization = "CudaSharp.Vision/5";
    string FixedVersion => _plan.HasCustomBatchNorm ? CustomNormalization :
        Optimizer is AdamW { Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8f } ? DefaultAdam : "CudaSharp.Vision/2";
    string ScheduledVersion => _plan.HasCustomBatchNorm ? ScheduledCustomNormalization : ScheduledAdam;

    byte[] Description(string version)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        // Version 1 implicitly specifies default AdamW and stores its two moments consecutively.
        if (version != DefaultAdam)
        {
            switch (Optimizer)
            {
                case AdamW adam:
                    writer.Write(nameof(AdamW));
                    writer.Write(adam.Beta1);
                    writer.Write(adam.Beta2);
                    writer.Write(adam.Epsilon);
                    break;
                case Sgd sgd:
                    writer.Write(nameof(Sgd));
                    writer.Write(sgd.Momentum);
                    writer.Write(sgd.Nesterov);
                    break;
                default:
                    throw new NotSupportedException(Optimizer.GetType().Name);
            }
        }
        writer.Write(_plan.Loss.ToString());
        writer.Write(_plan.Layers.Length);
        foreach (var l in _plan.Layers)
        {
            writer.Write(l.Op.ToString());
            writer.Write(Array.IndexOf(_plan.Layers, l.Source));
            writer.Write(Array.IndexOf(_plan.Layers, l.Skip));
            writer.Write(l.Channels);
            writer.Write(l.Height);
            writer.Write(l.Width);
            writer.Write(l.KernelHeight);
            writer.Write(l.KernelWidth);
            writer.Write(l.Stride);
            writer.Write(l.Padding);
            writer.Write(l.Groups);
            writer.Write(l.ParameterCount);
            writer.Write(l.Rate);
            if (version is CustomNormalization or ScheduledCustomNormalization && l.Op == VisionLayer.Operation.BatchNorm)
            {
                writer.Write(l.Epsilon);
            }
        }
        return stream.ToArray();
    }

    unsafe void Download(CUdeviceptr ptr, Span<float> data)
    {
        if (data.IsEmpty)
        {
            return;
        }
        cuCtxPushCurrent(_context).Ok();
        try
        {
            fixed (float* p = data)
            {
                cuMemcpyDtoH_v2((IntPtr)p, ptr, Bytes(data.Length)).Ok();
            }
        }
        finally
        {
            cuCtxPopCurrent(out _).Ok();
        }
    }
}
