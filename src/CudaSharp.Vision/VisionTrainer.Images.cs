using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using static CudaSharp.Vision.ImageAugmentation;
using static CudaSharp.nvcuda;

namespace CudaSharp.Vision;

public sealed partial class VisionTrainer
{
    sealed class Slot
    {
        public IntPtr Host, Result;
        public CUdeviceptr Device;
        public CUevent Ready, Done;
        public int Pending;
    }

    readonly List<Slot> _slots = [];
    CUstream _transfer;

    /// <summary>Fits a shuffled classifier with linear warmup and cosine decay. Restores the epoch
    /// with the lowest validation loss. For individual epochs use <see cref="ImageTraining"/>.</summary>
    /// <remarks>Each call starts a new shuffle and schedule using the trainer seed and current optimizer state.
    /// See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public VisionEpoch FitImages(ImageDataset train, ImageDataset validation, int epochs, float peakRate,
        float weightDecay = 0, Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(validation);
        var options = new ImageFitOptions(epochs, peakRate) { WeightDecay = weightDecay };
        return FitImages(train, options, validation, progress, cancellationToken);
    }

    /// <summary>Fits a classifier with a schedule indexed by completed optimizer steps, restoring the epoch
    /// with lowest validation loss. See <see cref="LearningRates"/> for reusable schedules.</summary>
    public VisionEpoch FitImages(ImageDataset train, ImageDataset validation, int epochs, Func<int, float> learningRate,
        float weightDecay = 0, Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(validation);
        var options = new ImageFitOptions(epochs, learningRate) { WeightDecay = weightDecay };
        return FitImages(train, options, validation, progress, cancellationToken);
    }

    /// <summary>Trains all epochs and returns the final metrics. If given held-out validation data,
    /// selects and restores the epoch with lowest validation loss instead. Never pass the test split here.</summary>
    /// <remarks>Each epoch's shuffle and augmentation depend on the trainer seed and starting update.
    /// Progress includes every completed epoch, even the stopping epoch.</remarks>
    public VisionEpoch FitImages(ImageDataset train, ImageFitOptions options, ImageDataset? validation = null,
        Action<VisionEpoch>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        cancellationToken.ThrowIfCancellationRequested();
        var training = new ImageTraining(this, train);
        return training.Fit(options, validation, progress, cancellationToken);
    }

    /// <summary>Predicts one class-probability vector per unlabeled encoded image in input order.
    /// Splits larger inputs into device batches, including the exact tail.</summary>
    /// <remarks>Uses the training graph's byte layout and scaling. See
    /// <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#pinned-memory"/>.</remarks>
    public void PredictImages(ReadOnlySpan<byte> images, ImageFormat format, Span<float> output)
        => PredictImagesCore(images, format, output, probabilities: true);

    /// <summary>Predicts raw class scores, for example to combine predictions across augmented views.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public void PredictImageLogits(ReadOnlySpan<byte> images, ImageFormat format, Span<float> output)
        => PredictImagesCore(images, format, output, probabilities: false);

    void PredictImagesCore(ReadOnlySpan<byte> images, ImageFormat format, Span<float> output, bool probabilities)
    {
        CheckFormat(format);
        var stride = ImageDataset.EncodedSize(format, InputSize);
        if (images.IsEmpty || images.Length % stride != 0)
        {
            throw new ArgumentException("Expected one or more complete encoded images.", nameof(images));
        }
        var samples = images.Length / stride;
        if (output.Length != (long)samples * OutputSize || images.Overlaps(MemoryMarshal.AsBytes(output)))
        {
            throw new ArgumentException("Expected one non-overlapping output vector per image.", nameof(output));
        }
        cuCtxPushCurrent(_context).Ok();
        try
        {
            EnsureSlots();
            while (samples > 0)
            {
                var n = Math.Min(_capacity, samples);
                var bytes = n * stride;
                images[..bytes].CopyTo(HostBytes(_slots[0].Host, bytes));
                var graph = Graph(Mode.Predict, n, format, 0);
                cuGraphLaunch(graph, _stream).Ok();
                cuStreamSynchronize(_stream).Ok();
                CopyPredictions(n, output[..(n * OutputSize)], probabilities);
                images = images[bytes..];
                output = output[(n * OutputSize)..];
                samples -= n;
            }
        }
        finally
        {
            cuCtxPopCurrent(out _).Ok();
        }
    }

    static unsafe Span<byte> HostBytes(IntPtr pointer, int count) => new((void*)pointer, count);

    /// <summary>Prepares pinned staging buffers and captures the full and optional tail batch graphs without training.</summary>
    public void PrepareImages(ImageFormat format, int tailSize = 0)
    {
        CheckFormat(format);
        ArgumentOutOfRangeException.ThrowIfNegative(tailSize);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tailSize, _capacity);
        cuCtxPushCurrent(_context).Ok();
        try
        {
            EnsureSlots();
            for (var i = 0; i < 2; ++i)
            {
                Graph(Mode.Train, _capacity, format, i);
                if (tailSize > 0)
                {
                    Graph(Mode.Train, tailSize, format, i);
                }
            }
        }
        finally
        {
            cuCtxPopCurrent(out _).Ok();
        }
    }

    /// <summary>Streams one classification epoch, overlapping upload of the next batch with graph execution.</summary>
    /// <remarks>The rate function receives the zero-based optimizer update index. Input memory may be reused
    /// when enumeration advances. See <see href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"/>.</remarks>
    public VisionMetrics TrainImages(IEnumerable<ImageBatch> batches, ImageFormat format,
        Func<int, float> learningRate, float weightDecay = 0, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(learningRate);
        TrainingParameters.CheckDecay(weightDecay);
        return StreamImages(batches, format, (update, _) => new(learningRate(update), weightDecay), cancellationToken);
    }

    /// <summary>Streams a training epoch using an absolute optimizer schedule.</summary>
    /// <remarks>See <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html"/>.</remarks>
    public VisionMetrics TrainImages(IEnumerable<ImageBatch> batches, ImageFormat format,
        Func<int, TrainingParameters> schedule, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(schedule);
        return StreamImages(batches, format, (update, _) => schedule(update), cancellationToken);
    }

    /// <summary>Evaluates a stream of encoded images without updating the model.</summary>
    public VisionMetrics EvaluateImages(IEnumerable<ImageBatch> batches, ImageFormat format,
        CancellationToken cancellationToken = default) => StreamImages(batches, format, null, cancellationToken);

    /// <summary>Scores every sample once in dataset order, without augmentation or optimizer updates.</summary>
    public VisionMetrics EvaluateImages(ImageDataset dataset, CancellationToken cancellationToken = default)
    {
        CheckDataset(dataset);
        var order = Enumerable.Range(0, dataset.Count).ToArray();
        return RunDataset(dataset, order, null, null, cancellationToken);
    }

    /// <summary>Scores every sample without augmentation or updates and writes one result per
    /// dataset index. The caller can reuse the buffer for later evaluations and sampling decisions.</summary>
    /// <remarks>Uses the same <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">graphs</see>
    /// and transfers as <see cref="EvaluateImages(ImageDataset, CancellationToken)"/>.</remarks>
    public VisionMetrics EvaluateSamples(ImageDataset dataset, Memory<ImageSample> results,
        CancellationToken cancellationToken = default)
    {
        CheckDataset(dataset);
        if (results.Length != dataset.Count)
        {
            throw new ArgumentException("Expected one result per dataset index.", nameof(results));
        }
        var order = Enumerable.Range(0, dataset.Count).ToArray();
        return RunDataset(dataset, order, null, null, cancellationToken, results: results);
    }

    internal void CheckDataset(ImageDataset dataset)
    {
        ArgumentNullException.ThrowIfNull(dataset);
        CheckFormat(dataset.Format);
        var input = _plan.Layers[0];
        if (dataset.Channels != input.Channels || dataset.Height != input.Height || dataset.Width != input.Width)
        {
            throw new ArgumentException("The dataset shape does not match the network input.", nameof(dataset));
        }
    }

    internal VisionMetrics RunDataset(ImageDataset dataset, ReadOnlyMemory<int> order, Random? random,
        Func<int, int, TrainingParameters>? schedule, CancellationToken cancellationToken,
        Action<Span<Transform>>? sample = null, Memory<ImageSample> results = default,
        Action<int, ReadOnlySpan<ImageSample>>? completed = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var start = 0;
        using var stream = dataset.OpenStream(order);
        return RunImages(dataset.Format, NextCount, Read, schedule, cancellationToken, sample,
            results.IsEmpty ? null : Collect);

        int NextCount() => Math.Min(_capacity, order.Length - start);

        void Read(Span<byte> images, Span<int> labels)
        {
            if (stream == null)
            {
                dataset.ReadBatch(order.Slice(start, labels.Length), images, labels, random);
            }
            else
            {
                stream.ReadBatch(images, labels, random);
            }
            start += labels.Length;
        }

        void Collect(int offset, ReadOnlySpan<int> labels, ReadOnlySpan<float> metrics)
        {
            var batch = results.Span.Slice(offset, labels.Length);
            var indices = order.Span.Slice(offset, labels.Length);
            for (var i = 0; i < batch.Length; ++i)
            {
                batch[i] = new(indices[i], labels[i], metrics[2 * i], metrics[2 * i + 1] != 0);
            }
            completed?.Invoke(offset, batch);
        }
    }

    void CheckFormat(ImageFormat format)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_plan.Loss != VisionLoss.CrossEntropy || !Enum.IsDefined(format) ||
            (format is ImageFormat.Bgr24 or ImageFormat.ImageNetBgr24 && _plan.Layers[0].Channels != 3))
        {
            throw new ArgumentException("Expected classification and a compatible input format.", nameof(format));
        }
    }

    void EnsureSlots()
    {
        if (_transfer == default)
        {
            cuStreamCreate(out _transfer, 0).Ok();
        }
        var bytes = checked((ControlSize + _capacity) * sizeof(float) +
            _capacity * (InputSize + Unsafe.SizeOf<Transform>()));
        if (_slots.Count < 2)
        {
            CheckDeviceMemory((2L - _slots.Count) * bytes);
        }
        while (_slots.Count < 2)
        {
            var slot = new Slot();
            cuMemAllocHost(out slot.Host, (nuint)bytes).Ok();
            cuMemAllocHost(out slot.Result, Bytes(2 * _capacity)).Ok();
            cuMemAlloc_v2(out slot.Device, (nuint)bytes).Ok();
            cuEventCreate(out slot.Ready, (uint)CUevent_flags.CU_EVENT_DISABLE_TIMING).Ok();
            cuEventCreate(out slot.Done, (uint)CUevent_flags.CU_EVENT_DISABLE_TIMING).Ok();
            _slots.Add(slot);
        }
    }

    VisionMetrics StreamImages(IEnumerable<ImageBatch> batches, ImageFormat format,
        Func<int, int, TrainingParameters>? schedule, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(batches);
        CheckFormat(format);
        using var enumerator = batches.GetEnumerator();
        return RunImages(format, NextCount, Read, schedule, cancellationToken);

        int NextCount()
        {
            if (!enumerator.MoveNext())
            {
                return 0;
            }
            var n = enumerator.Current.Labels.Length;
            if (n == 0 || n > _capacity)
            {
                throw new ArgumentException("Expected a nonempty batch within capacity.", nameof(batches));
            }
            return n;
        }

        void Read(Span<byte> images, Span<int> labels)
        {
            var batch = enumerator.Current;
            if (batch.Images.Length != images.Length)
            {
                throw new ArgumentException("Invalid encoded image length.", nameof(batches));
            }
            batch.Labels.Span.CopyTo(labels);
            batch.Images.Span.CopyTo(images);
        }
    }

    // Both indexed readers and caller-owned streams use the same upload, graph and result pipeline.
    VisionMetrics RunImages(ImageFormat format, Func<int> nextCount, Action<Span<byte>, Span<int>> read,
        Func<int, int, TrainingParameters>? schedule, CancellationToken cancellationToken,
        Action<Span<Transform>>? sample = null,
        Action<int, ReadOnlySpan<int>, ReadOnlySpan<float>>? collect = null)
    {
        var mode = schedule == null ? Mode.Evaluate : Mode.Train;
        var imageBytes = ImageDataset.EncodedSize(format, InputSize);
        var transformBytes = sample == null ? 0 : Unsafe.SizeOf<Transform>();
        var samples = 0;
        double loss = 0, error = 0;
        cuCtxPushCurrent(_context).Ok();
        try
        {
            EnsureSlots();
            var index = 0;
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var n = nextCount();
                if (n == 0)
                {
                    break;
                }
                var slot = _slots[index];
                Finish(slot);
                cancellationToken.ThrowIfCancellationRequested();
                Control control = default;
                double? product = null;
                if (schedule != null)
                {
                    var parameters = schedule(Updates, n);
                    cancellationToken.ThrowIfCancellationRequested();
                    control = Schedule(parameters, out product);
                }
                var headerBytes = (ControlSize + n) * sizeof(float);
                var bytes = headerBytes + n * (transformBytes + imageBytes);
                var buffer = HostBytes(slot.Host, bytes);
                if (sample != null)
                {
                    control = control with { Augment = 1 };
                    var transforms = buffer.Slice(headerBytes, n * transformBytes);
                    sample(MemoryMarshal.Cast<byte, Transform>(transforms));
                }
                MemoryMarshal.Write(buffer, in control);
                var labels = MemoryMarshal.Cast<byte, int>(buffer.Slice(ControlSize * sizeof(float), n * sizeof(int)));
                read(buffer[(headerBytes + n * transformBytes)..], labels);
                if (labels.ContainsAnyExceptInRange(0, OutputSize - 1))
                {
                    throw new ArgumentException("Image label outside the network's class range.");
                }
                cancellationToken.ThrowIfCancellationRequested();

                var graph = Graph(mode, n, format, index);
                cuMemcpyHtoDAsync_v2(slot.Device, slot.Host, (nuint)bytes, _transfer).Ok();
                cuEventRecord(slot.Ready, _transfer).Ok();
                cuStreamWaitEvent(_stream, slot.Ready).Ok();
                cuGraphLaunch(graph, _stream).Ok();
                cuEventRecord(slot.Done, _stream).Ok();
                slot.Pending = n;
                if (schedule != null)
                {
                    _beta1Product = product;
                    Updates++;
                }
                index ^= 1;
            }
            Finish(_slots[index]);
            Finish(_slots[index ^ 1]);
        }
        finally
        {
            try
            {
                cuStreamSynchronize(_transfer).Ok();
                cuStreamSynchronize(_stream).Ok();
                foreach (var slot in _slots)
                {
                    slot.Pending = 0;
                }
            }
            finally
            {
                cuCtxPopCurrent(out _).Ok();
            }
        }
        if (samples == 0)
        {
            throw new InvalidOperationException("An epoch must contain labeled images.");
        }
        return new(samples, loss / samples, error / samples);

        void Finish(Slot slot)
        {
            if (slot.Pending == 0)
            {
                return;
            }
            cuEventSynchronize(slot.Done).Ok();
            var values = Host(slot.Result, 2 * slot.Pending);
            for (var i = 0; i < values.Length; i += 2)
            {
                loss += values[i];
                error += values[i + 1];
            }
            if (!double.IsFinite(loss))
            {
                throw new ArithmeticException("Non-finite training result. Restore a checkpoint before continuing.");
            }
            if (collect != null)
            {
                var labels = HostBytes(slot.Host + ControlSize * sizeof(float), slot.Pending * sizeof(int));
                collect(samples, MemoryMarshal.Cast<byte, int>(labels), values);
            }
            samples = checked(samples + slot.Pending);
            slot.Pending = 0;
        }
    }
}
