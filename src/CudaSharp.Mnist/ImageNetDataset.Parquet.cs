using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CudaSharp.Vision;
using Parquet;
using Parquet.Schema;

namespace CudaSharp.Mnist;

sealed partial class ImageNetDataset
{
    sealed record ParquetGroup(string Path, int Index, BitmapGroup? Bitmaps = null);

    static readonly FieldPath s_bytes = new("image", "bytes");
    static readonly FieldPath s_path = new("image", "path");
    static readonly FieldPath s_label = new("label");

    static async Task<(ImageNetDataset Train, ImageNetDataset Validation)> OpenParquetAsync(
        string directory, int validationSize, DatasetKind kind, string? bitmapCache, int bitmapSize)
    {
        var train = Shards(directory, "train");
        var validation = validationSize == 0 ? Shards(directory, "validation") : null;
        var subset = kind == DatasetKind.ImageNet100
            ? ImageNet100Classes.Order(StringComparer.Ordinal).Index()
                .ToDictionary(p => p.Item, p => p.Index, StringComparer.Ordinal)
            : null;
        if (bitmapCache != null)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bitmapSize);
            bitmapCache = Directory.CreateDirectory(Path.Combine(bitmapCache, $"bgr24-v1-{bitmapSize}")).FullName;
            Console.WriteLine($"ImageNet bitmap cache: {bitmapCache}");
        }
        var samples = await IndexParquetAsync(train, subset, bitmapCache, bitmapSize);
        var classes = ClassCount(samples, "train");
        if (validation == null)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(validationSize, samples.Length);
            // Pick a fixed holdout without scattering each compressed group across the split.
            var heldOut = new bool[samples.Length];
            heldOut.AsSpan(0, validationSize).Fill(true);
            new Random(42).Shuffle(heldOut);
            var training = new Sample[samples.Length - validationSize];
            var scoring = new Sample[validationSize];
            int t = 0, v = 0;
            for (var i = 0; i < samples.Length; ++i)
            {
                if (heldOut[i])
                {
                    scoring[v++] = samples[i];
                }
                else
                {
                    training[t++] = samples[i];
                }
            }
            return (new(training, classes), new(scoring, classes));
        }
        var evaluation = await IndexParquetAsync(validation, subset, bitmapCache, bitmapSize);
        if (ClassCount(evaluation, "validation") != classes)
        {
            throw new InvalidDataException("Parquet train and validation labels do not match.");
        }
        return (new(samples, classes), new(evaluation, classes));

        int ClassCount(Sample[] rows, string split)
        {
            var labels = rows.Select(s => s.Label).ToHashSet();
            CheckClassCount(kind, labels.Count, split);
            if (labels.Min() != 0 || labels.Max() != labels.Count - 1)
            {
                throw new InvalidDataException($"Expected contiguous zero-based labels in Parquet {split}.");
            }
            return labels.Count;
        }
    }

    static string[] Shards(string directory, string split)
    {
        var paths = Directory.GetFiles(directory, $"{split}-*.parquet");
        if (paths.Length == 0)
        {
            throw new FileNotFoundException($"No {split} Parquet shards in '{directory}'.");
        }
        Array.Sort(paths, StringComparer.Ordinal);
        for (var i = 0; i < paths.Length; ++i)
        {
            var expected = $"{split}-{i:D5}-of-{paths.Length:D5}.parquet";
            if (Path.GetFileName(paths[i]) != expected)
            {
                throw new InvalidDataException($"Incomplete or mixed {split} shards: expected '{expected}', found '{paths[i]}'.");
            }
        }
        return paths;
    }

    static async Task<Sample[]> IndexParquetAsync(string[] paths, Dictionary<string, int>? subset,
        string? bitmapCache, int bitmapSize)
    {
        // Decoding uses parallel workers inside each shard. Bound the number of resident compressed groups.
        var shards = new Sample[paths.Length][];
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = bitmapCache == null ? Environment.ProcessorCount : 2 };
        await Parallel.ForAsync(0, paths.Length, parallel, async (i, token) =>
        {
            var path = paths[i];
            await using var reader = await ParquetReader.CreateAsync(path, cancellationToken: token);
            var schema = reader.Schema;
            var bytes = schema.FindDataField(s_bytes);
            if (bytes.ClrType != typeof(ReadOnlyMemory<byte>) || bytes.MaxRepetitionLevel != 0)
            {
                throw new InvalidDataException($"Expected a binary image.bytes column in '{path}'.");
            }
            var field = schema.FindDataField(subset == null ? s_label : s_path);
            var metadata = reader.Metadata ?? throw new InvalidDataException($"Missing Parquet metadata in '{path}'.");
            var count = checked((int)metadata.NumRows);
            var bitmaps = bitmapCache == null ? null :
                await OpenBitmapsAsync(reader, bytes, path, count, bitmapCache, bitmapSize, token);
            var samples = new List<Sample>(subset == null ? count : 0);
            for (var j = 0; j < reader.RowGroupCount; ++j)
            {
                var group = new ParquetGroup(path, j, bitmaps?[j]);
                using var rows = reader.OpenRowGroupReader(j);
                if (subset == null)
                {
                    var labels = await ReadColumnAsync<long>(rows, field, group);
                    for (var row = 0; row < labels.Length; ++row)
                    {
                        samples.Add(new(null, checked((int)labels[row]), Group: group, Row: row));
                    }
                }
                else
                {
                    // Both Hub splits end image.path with "_<synset>.JPEG", including validation.
                    var names = await ReadColumnAsync<ReadOnlyMemory<char>>(rows, field, group);
                    var lookup = subset.GetAlternateLookup<ReadOnlySpan<char>>();
                    for (var row = 0; row < names.Length; ++row)
                    {
                        var name = Path.GetFileNameWithoutExtension(names[row].Span);
                        var synset = name[(name.LastIndexOf('_') + 1)..];
                        if (synset.Length != 9 || synset[0] != 'n' || synset[1..].ContainsAnyExceptInRange('0', '9'))
                        {
                            throw new InvalidDataException($"Missing ImageNet synset in '{names[row]}' in {group}.");
                        }
                        if (lookup.TryGetValue(synset, out var label))
                        {
                            samples.Add(new(null, label, Group: group, Row: row));
                        }
                    }
                }
            }
            shards[i] = samples.ToArray();
        });
        return shards.SelectMany(s => s).ToArray();
    }

    static async Task<T[]> ReadColumnAsync<T>(ParquetRowGroupReader rows, DataField field, ParquetGroup group,
        CancellationToken cancellationToken = default)
        where T : struct
    {
        if (field.ClrType != typeof(T) || field.MaxRepetitionLevel != 0)
        {
            throw new InvalidDataException($"Unexpected type for {field.Path} in {group}.");
        }
        var values = new T[checked((int)rows.RowCount)];
        Memory<int>? levels = field.MaxDefinitionLevel == 0 ? null : new int[values.Length];
        await rows.ReadRawAsync<T>(field, values, levels, null, cancellationToken);
        if (levels is { } definitions && definitions.Span.ContainsAnyExcept(field.MaxDefinitionLevel))
        {
            throw new InvalidDataException($"Null value in {field.Path} in {group}.");
        }
        return values;
    }

    static int[] GroupSizes(ArraySegment<Sample> samples)
    {
        var sizes = new List<int>();
        for (var start = 0; start < samples.Count;)
        {
            var end = start + 1;
            while (end < samples.Count && ReferenceEquals(samples[start].Group, samples[end].Group))
            {
                ++end;
            }
            sizes.Add(end - start);
            start = end;
        }
        return sizes.ToArray();
    }

    // Decompress one group ahead while OpenCV decodes the current group and CUDA trains the previous batch.
    sealed class ParquetImages(ImageNetDataset dataset, int size, ReadOnlyMemory<int> order) : IImageBatchStream
    {
        readonly CancellationTokenSource _stop = new();
        Task<ReadOnlyMemory<byte>[]>? _next;
        ReadOnlyMemory<byte>[] _images = [];
        int _start, _end;

        public void ReadBatch(Span<byte> images, Span<int> labels, Random? random)
        {
            var indices = order.Slice(_start, labels.Length);
            var batch = new ReadOnlyMemory<byte>[indices.Length];
            for (var i = 0; i < indices.Length; ++i)
            {
                if (_start + i == _end)
                {
                    Advance();
                }
                var sample = dataset._samples[indices.Span[i]];
                batch[i] = _images[sample.Row];
                if (batch[i].IsEmpty)
                {
                    throw new InvalidDataException($"Empty image in {sample.Group} row {sample.Row}.");
                }
            }
            dataset.ReadBatch(indices, images, labels, size, random, batch);
            _start += labels.Length;
        }

        void Advance()
        {
            var group = GroupAt(_end);
            var pending = _next ?? Load(group);
            _next = null;
            _images = pending.GetAwaiter().GetResult();
            do
            {
                ++_end;
            } while (_end < order.Length && ReferenceEquals(GroupAt(_end), group));
            if (_end < order.Length)
            {
                _next = Load(GroupAt(_end));
            }
        }

        ParquetGroup GroupAt(int index) => dataset._samples[order.Span[index]].Group
            ?? throw new InvalidDataException("Missing Parquet row group.");

        Task<ReadOnlyMemory<byte>[]> Load(ParquetGroup group) => Task.Run(async () =>
        {
            await using var reader = await ParquetReader.CreateAsync(group.Path, cancellationToken: _stop.Token);
            using var rows = reader.OpenRowGroupReader(group.Index);
            var field = reader.Schema.FindDataField(s_bytes);
            return await ReadColumnAsync<ReadOnlyMemory<byte>>(rows, field, group, _stop.Token);
        });

        public void Dispose()
        {
            using var stop = _stop;
            if (_next != null)
            {
                stop.Cancel();
                try
                {
                    _next.GetAwaiter().GetResult();
                }
                catch (OperationCanceledException) when (stop.IsCancellationRequested)
                {
                    // An interrupted epoch no longer needs the prefetched group.
                }
            }
        }
    }
}
