using System;
using System.IO;
using System.Threading.Tasks;
using CudaSharp.Vision;
using static CudaSharp.Mnist.MnistDataset;

namespace CudaSharp.Mnist;

sealed record TrainingData(string Name, int Classes, ImageDataset Train, ImageDataset Evaluation, string SplitName)
{
    internal static async Task<TrainingData> Load(TrainingOptions options)
    {
        var validationSize = options.ValidationSize;
        var format = options.Format;
        if (options.Dataset.IsImageNet())
        {
            var (train, validation) = await ImageNetDataset.OpenAsync(options.DataDirectory!, validationSize,
                options.Dataset, options.BitmapCache, options.BitmapSize);
            var size = options.ImageSize;
            return new($"ImageNet ({train.Classes} classes, {size}x{size})", train.Classes,
                train.AsDataset(size), validation.AsDataset(size), "Validation");
        }
        if (options.Dataset == DatasetKind.TinyImageNet)
        {
            var splits = await TinyImageNetDataset.Load(Cache("tiny-imagenet"), validationSize == 0);
            return InMemory("Tiny ImageNet", 3, 64, 200, splits.Train, splits.Validation, "Validation");
        }
        if (options.Dataset is DatasetKind.Cifar10 or DatasetKind.Cifar100)
        {
            var classes = options.Dataset == DatasetKind.Cifar10 ? 10 : 100;
            var splits = await CifarDataset.Load(Cache($"cifar{classes}"), classes);
            return InMemory($"CIFAR-{classes}", 3, 32, classes, splits.Train, splits.Test);
        }
        var fashion = options.Dataset == DatasetKind.Fashion;
        var kind = fashion ? MnistKind.Fashion : MnistKind.Digits;
        var directory = Cache(fashion ? "fashion_mnist" : "mnist");
        await EnsureDatasetFiles(directory, kind, includeTest: validationSize == 0);
        var training = Read(TrainImagesFileName, TrainLabelsFileName);
        var test = validationSize == 0 ? Read(TestImagesFileName, TestLabelsFileName) : default;
        return InMemory(fashion ? "Fashion-MNIST" : "MNIST", 1, 28, 10, training, test);

        string Cache(string name) => options.DataDirectory ?? Path.Combine(AppContext.BaseDirectory, name + "_data");

        ImageBatch Read(string imageFile, string labelFile)
        {
            var split = ReadSplit(directory, imageFile, labelFile);
            return format == ImageFormat.Bit1 ? split.PackBits() : split;
        }

        TrainingData InMemory(string name, int channels, int size, int classes,
            ImageBatch train, ImageBatch evaluation, string splitName = "Test")
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(validationSize, train.Labels.Length);
            if (validationSize > 0)
            {
                var split = train.Labels.Length - validationSize;
                evaluation = train.Slice(split, validationSize);
                train = train.Slice(0, split);
                splitName = "Validation";
            }
            return new(name, classes, Split(train), Split(evaluation), splitName);

            ImageDataset Split(ImageBatch data) => ImageDataset.FromMemory(data, format, channels, size, size);
        }
    }
}
