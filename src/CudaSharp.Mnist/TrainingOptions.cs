using System;
using System.Globalization;
using CudaSharp.Vision;

namespace CudaSharp.Mnist;

enum DatasetKind
{
    Mnist, Fashion, Cifar10, Cifar100, TinyImageNet, ImageNet, ImageNet100, ImageNet1000
}

static class DatasetKinds
{
    internal static bool IsImageNet(this DatasetKind dataset) =>
        dataset is DatasetKind.ImageNet or DatasetKind.ImageNet100 or DatasetKind.ImageNet1000;
}

sealed record TrainingOptions(DatasetKind Dataset, TrainingPreset Model, ImageFormat Format,
    ImageFitOptions Fit, int BatchSize, Optimizer Optimizer, int Seed, bool Fuse,
    int ValidationSize, bool Best, int ImageSize, string? DataDirectory, string? Save, bool OneCycle,
    int? SamplesPerEpoch, double ReplayFraction, bool FullFirstEpoch, bool UniformSampling,
    int TrainScoreEpochs, string? BitmapCache, int BitmapSize, VisionPrecision Precision)
{
    internal bool ReplayHard => ReplayFraction > 0;

    internal const string Help = """
        --train [--dataset mnist|fashion|cifar-10|cifar-100|tiny-imagenet|imagenet-100|imagenet-1000|imagenet]
                [--network compact|fast-mnist|fashion|airbench|resnet|mobile|vit-tiny|vit-small]
                [--bit1] [--epochs N] [--batch-size N] [--lr RATE] [--seed N] [--deterministic] [--augment]
                [--optimizer adamw|sgd|nesterov] [--momentum RATE | --one-cycle] [--weight-decay RATE]
                [--samples-per-epoch N] [--full-first-epoch] [--uniform-sampling]
                [--replay-hard | --replay-fraction FRACTION] [--validation-size N] [--best] [--patience N]
                [--train-score-epochs N]
                [--data-dir PATH] [--image-size N] [--bitmap-cache PATH [--bitmap-size N]]
                [--precision fp32|bf16|fp16] [--save MODEL.onnx] [--unfused]
        Default: one shuffled compact MNIST epoch, 8-bit grayscale, batch 160, peak AdamW rate 0.012.
        --lr overrides the model's peak rate. SGD defaults to zero momentum, Nesterov to 0.9.
        --one-cycle uses a 30% cosine rise then cosine decay, with inverse momentum (AdamW beta1
        or SGD/Nesterov momentum) from 0.95 to 0.85 and back. Otherwise uses warmup and cosine decay.
        Weight decay defaults to zero, or 0.05 for ViT with AdamW (decoupled for AdamW, L2 for SGD).
        --precision defaults to fp32. bf16 and fp16 store feature maps in 16 bits and use Tensor Cores
        for eligible dense, convolution and attention products, with FP32 gradient buffers, reductions and optimizer state.
        Defaults: compact (MNIST), fashion, airbench (CIFAR-10), resnet (CIFAR-100/Tiny), mobile (ImageNet).
        ViT presets are supervised examples for color datasets. ImageNet ViT uses 16x16 patches (up to 384 tokens).
        --unfused also disables shared-memory tiling for wide pointwise projections, for comparison.
        --bit1 thresholds pixels at 128. --fashion selects Fashion-MNIST and implies --train.
        --seed (default 42) controls initialization, shuffle, augmentation and dropout. Training is deterministic
        with the same data, seed, settings, GPU and software. --deterministic is accepted for compatibility.
        --augment adds random horizontal flips and reflected crops to CIFAR and Tiny ImageNet training.
        --samples-per-epoch draws a shuffled training subset without reducing evaluation coverage.
        --full-first-epoch applies the draw budget only after the first epoch.
        On ImageNet Parquet, fresh draws use a random window of shuffled groups to limit reads.
        Images have equal selection probability but draws are correlated; use mixed-class shards.
        --uniform-sampling selects fresh draws uniformly without replacement, then groups them for reading.
        --replay-hard replaces 20% of draws after epoch one with the highest-loss of four prior draws.
        --replay-fraction sets that fraction in [0, 1); zero uses only fresh draws.
        --train-score-epochs scores the full training split in inference mode for the first N epochs.
        Training scores never select checkpoints and do not supply sampler feedback.
        --data-dir selects a cache directory dedicated to the chosen dataset.
        ImageNet accepts Hugging Face ILSVRC/imagenet-1k Parquet shards in --data-dir or its data subfolder.
        Parquet training shuffles row groups, then images within each group. By default no extraction.
        --bitmap-cache G:\ImageNet\bitmaps builds or reuses uncompressed BGR24 shards before training.
        Requires ImageNet Parquet. Both 100 and 1K share all source rows; allow hundreds of GB on SSD.
        --bitmap-size sets the cached short side (default 256), preserving aspect ratio, no upscaling,
        long side capped at twice that size. Crops and flips still run per draw. Keep the original shards.
        Also supported: train/<class> and val/<class> images or ILSVRC2012_img_train.tar and ILSVRC2012_img_val.tar.
        Archive validation caches verified TFDS validation_labels.txt. --validation-size needs only training data.
        imagenet-100 selects the CMC synsets by image.path in Parquet, or accepts a prepared 100-class tree.
        imagenet-1000 requires 1,000 classes. Use imagenet for arbitrary class counts.
        Labels follow ordinal class names or the original Parquet label IDs. --image-size defaults to 224.
        ImageNet uses random resized crops and horizontal flips; evaluation uses an 87.5% center crop.
        --validation-size holds out N training images (fixed shuffle for ImageNet, tail otherwise).
        --best validates after each epoch and restores the lowest-loss checkpoint. Requires validation data.
        --patience N implies --best and stops after N consecutive epochs without lower validation loss.
        Without --best or --patience only the final epoch is scored. Test splits never select checkpoints.
        Epoch time includes shuffle, reading, transfers, updates and synchronization; excludes setup and scoring.
        Fit includes progress, validation and checkpoint selection. Total includes setup and scoring, not ONNX export.
        ONNX expects NCHW floats scaled by 1/255 (binary for --bit1, RGB for CIFAR, BGR for ImageNet).
        """;

    internal static TrainingOptions Parse(string[] args)
    {
        var dataset = DatasetKind.Mnist;
        string? network = null, save = null, directory = null, bitmapCache = null;
        int? batch = null, size = null, patience = null, samples = null, bitmapSize = null;
        var optimizerName = "adamw";
        float? rate = null, momentum = null, decay = null;
        var epochs = 1;
        var validation = 0;
        var seed = 42;
        var fuse = true;
        var binary = false;
        var best = false;
        var augment = false;
        var oneCycle = false;
        var fullFirstEpoch = false;
        var uniformSampling = false;
        var trainScoreEpochs = 0;
        double? replayFraction = null;
        var precision = VisionPrecision.Float32;
        for (var i = 0; i < args.Length; ++i)
        {
            switch (args[i])
            {
                case "--train":
                case "--deterministic": break;
                case "--unfused": fuse = false; break;
                case "--bit1": binary = true; break;
                case "--augment": augment = true; break;
                case "--one-cycle": oneCycle = true; break;
                case "--samples-per-epoch": samples = Integer(); break;
                case "--full-first-epoch": fullFirstEpoch = true; break;
                case "--uniform-sampling": uniformSampling = true; break;
                case "--train-score-epochs": trainScoreEpochs = Integer(); break;
                case "--replay-hard": SetReplayFraction(0.2); break;
                case "--replay-fraction": SetReplayFraction(double.Parse(Value(), CultureInfo.InvariantCulture)); break;
                case "--precision":
                    precision = Value().ToLowerInvariant() switch
                    {
                        "fp32" => VisionPrecision.Float32,
                        "bf16" => VisionPrecision.BFloat16,
                        "fp16" => VisionPrecision.Float16,
                        _ => throw new ArgumentException("--precision requires fp32, bf16 or fp16.")
                    };
                    break;
                case "--best": best = true; break;
                case "--fashion": dataset = DatasetKind.Fashion; break;
                case "--dataset": dataset = ParseDataset(Value()); break;
                case "--network": network = Value().ToLowerInvariant(); break;
                case "--seed": seed = Integer(); break;
                case "--save": save = Value(); break;
                case "--data-dir": directory = Value(); break;
                case "--bitmap-cache": bitmapCache = Value(); break;
                case "--bitmap-size": bitmapSize = Integer(); break;
                case "--image-size": size = Integer(); break;
                case "--epochs": epochs = Integer(); break;
                case "--batch-size": batch = Integer(); break;
                case "--validation-size": validation = Integer(); break;
                case "--patience": patience = Integer(); best = true; break;
                case "--optimizer": optimizerName = Value().ToLowerInvariant(); break;
                case "--lr": rate = Number(); break;
                case "--momentum": momentum = Number(); break;
                case "--weight-decay": decay = Number(); break;
                default: throw new ArgumentException($"Unknown training option: {args[i]}");
            }

            string Value() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for {args[i]}");
            int Integer() => int.Parse(Value(), CultureInfo.InvariantCulture);
            float Number() => float.Parse(Value(), CultureInfo.InvariantCulture);

            void SetReplayFraction(double fraction)
            {
                if (replayFraction.HasValue)
                {
                    throw new ArgumentException("Specify just one replay option.");
                }
                if (!(fraction >= 0 && fraction < 1))
                {
                    throw new ArgumentOutOfRangeException(nameof(fraction), "Replay fraction must be in [0, 1).");
                }
                replayFraction = fraction;
            }
        }
        var model = TrainingPreset.Resolve(dataset, network);
        if (oneCycle && momentum != null)
        {
            throw new ArgumentException("--one-cycle schedules momentum and cannot be combined with --momentum.");
        }
        Optimizer optimizer = optimizerName switch
        {
            "adamw" when momentum == null => new AdamW(),
            "adamw" => throw new ArgumentException("--momentum requires SGD or Nesterov."),
            "sgd" => new Sgd(oneCycle ? 0.95f : momentum ?? 0),
            "nesterov" => new Sgd(oneCycle ? 0.95f : momentum ?? 0.9f, nesterov: true),
            _ => throw new ArgumentException($"Unknown optimizer: {optimizerName}")
        };
        var batchSize = batch ?? model.BatchSize;
        if (samples is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(samples));
        }
        ArgumentOutOfRangeException.ThrowIfNegative(trainScoreEpochs);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(trainScoreEpochs, epochs);
        var fit = new ImageFitOptions(epochs, rate ?? model.PeakRate)
        {
            WeightDecay = decay ?? (optimizer is AdamW ? model.WeightDecay : 0),
            Patience = patience,
            Augmentation = !augment ? default : dataset switch
            {
                DatasetKind.Cifar10 or DatasetKind.Cifar100 => new(4, horizontalFlip: true),
                DatasetKind.TinyImageNet => new(8, horizontalFlip: true),
                _ => throw new ArgumentException("--augment requires CIFAR or Tiny ImageNet.")
            }
        };
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        ArgumentOutOfRangeException.ThrowIfNegative(validation);
        if (size != null && (!dataset.IsImageNet() || size <= 0))
        {
            throw new ArgumentException("--image-size requires ImageNet and a positive size.");
        }
        if (dataset.IsImageNet() && string.IsNullOrWhiteSpace(directory))
        {
            throw new ArgumentException("ImageNet requires --data-dir pointing to the local dataset root.");
        }
        if (bitmapCache != null && (!dataset.IsImageNet() || string.IsNullOrWhiteSpace(bitmapCache)))
        {
            throw new ArgumentException("--bitmap-cache requires ImageNet and a cache directory.");
        }
        if (bitmapSize != null && (bitmapCache == null || bitmapSize <= 0))
        {
            throw new ArgumentException("--bitmap-size requires --bitmap-cache and a positive size.");
        }
        if (best && validation == 0 && dataset != DatasetKind.TinyImageNet && !dataset.IsImageNet())
        {
            throw new ArgumentException("--best and --patience require --validation-size for a dataset with a test split.");
        }
        var format = dataset switch
        {
            DatasetKind.Mnist or DatasetKind.Fashion when binary => ImageFormat.Bit1,
            _ when binary => throw new ArgumentException("--bit1 is only available for MNIST and Fashion-MNIST."),
            DatasetKind.TinyImageNet => ImageFormat.Bgr24,
            _ when dataset.IsImageNet() => ImageFormat.Bgr24,
            _ => ImageFormat.Planar8
        };
        return new(dataset, model, format, fit, batchSize, optimizer, seed, fuse,
            validation, best, size ?? 224, directory, save, oneCycle, samples, replayFraction ?? 0,
            fullFirstEpoch, uniformSampling, trainScoreEpochs, bitmapCache, bitmapSize ?? 256, precision);
    }

    static DatasetKind ParseDataset(string name) => name.ToLowerInvariant() switch
    {
        "mnist" => DatasetKind.Mnist,
        "fashion" => DatasetKind.Fashion,
        "cifar10" or "cifar-10" => DatasetKind.Cifar10,
        "cifar100" or "cifar-100" => DatasetKind.Cifar100,
        "tiny-imagenet" => DatasetKind.TinyImageNet,
        "imagenet100" or "imagenet-100" => DatasetKind.ImageNet100,
        "imagenet1000" or "imagenet-1000" or "imagenet-1k" => DatasetKind.ImageNet1000,
        "imagenet" => DatasetKind.ImageNet,
        _ => throw new ArgumentException($"Unknown dataset: {name}")
    };
}

sealed record TrainingPreset(string Name, Func<int, VisionModule> Build,
    int BatchSize = 160, float PeakRate = 0.003f, float WeightDecay = 0)
{
    internal static TrainingPreset Resolve(DatasetKind dataset, string? network)
    {
        network ??= dataset switch
        {
            DatasetKind.Mnist => "compact",
            DatasetKind.Fashion => "fashion",
            DatasetKind.Cifar10 => "airbench",
            DatasetKind.Cifar100 or DatasetKind.TinyImageNet => "resnet",
            _ when dataset.IsImageNet() => "mobile",
            _ => throw new ArgumentOutOfRangeException(nameof(dataset))
        };
        var grayscale = dataset is DatasetKind.Mnist or DatasetKind.Fashion;
        var cifar = dataset is DatasetKind.Cifar10 or DatasetKind.Cifar100;
        return network switch
        {
            "compact" => new(network, VisionModels.Compact, PeakRate: 0.012f),
            "fashion" when grayscale => new(network, VisionModels.Fashion),
            "fast-mnist" when grayscale => new(network, VisionModels.FastMnist, 256, 0.01f),
            "airbench" when cifar => new(network, VisionModels.AirbenchSmall),
            "resnet" when cifar => new(network, VisionModels.CifarResNet),
            "resnet" when dataset == DatasetKind.TinyImageNet => new(network, VisionModels.TinyImageNet),
            "mobile" when dataset.IsImageNet() => new(network, n => VisionModels.MobileNetV4Small(n), 64),
            "mobile" => new(network, n => VisionModels.MobileNetV4Small(n, divisor: 4), 128),
            "vit-tiny" when !grayscale => new(network, n => VisionModels.ViTTiny(n, PatchSize()), 32, 0.001f, 0.05f),
            "vit-small" when !grayscale => new(network, n => VisionModels.ViTSmall(n, PatchSize()), 16, 0.001f, 0.05f),
            _ => throw new ArgumentException($"Unsupported network '{network}' for {dataset}.")
        };

        int PatchSize() => cifar ? 4 : dataset == DatasetKind.TinyImageNet ? 8 : 16;
    }
}
