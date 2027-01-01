using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using Google.Protobuf;
using Onnx;
using static CudaSharp.Vision.VisionLayer;
using static Onnx.AttributeProto.Types;

namespace CudaSharp.Vision;

public sealed partial class VisionTrainer
{
    /// <summary>Exports the inference graph with dynamic NCHW input and a batch of output vectors.</summary>
    /// <remarks>Exports the logical FP32 graph and master weights, not the trainer's mixed-precision
    /// rounding. Dropout is removed; classification includes softmax. See
    /// <see href="https://docs.nvidia.com/deeplearning/tensorrt/latest/"/>.</remarks>
    public void ExportOnnx(Stream destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        var parameters = new float[ParameterCount];
        var stats = new float[2 * _plan.StatCount];
        Download(_parameters, parameters);
        Download(_stats, stats);
        var graph = new GraphProto { Name = "CudaSharp.Vision" };
        var input = _plan.Layers[0];
        graph.Input.Add(Value("images", input.Channels, input.Height, input.Width));
        graph.Output.Add(Value("predictions", OutputSize));
        var names = new Dictionary<VisionLayer, string> { [input] = "images" };
        var p = 0;
        var s = 0;
        for (var i = 1; i < _plan.Layers.Length; ++i)
        {
            var layer = _plan.Layers[i];
            var x = names[layer.Source!];
            var y = $"layer{i}";
            var c = layer.Channels;
            var pad = layer.Padding;
            switch (layer.Op)
            {
                case Operation.Conv:
                case Operation.Dense:
                    var dense = layer.Op == Operation.Dense;
                    if (dense)
                    {
                        Node("Flatten", y + ".flat", x);
                        x = y + ".flat";
                    }
                    var affine = Node(dense ? "Gemm" : "Conv", dense ? y + ".vector" : y, x);
                    long[] dims = dense ? [c, layer.FanIn] :
                        [c, layer.Source!.Channels / layer.Groups, layer.KernelHeight, layer.KernelWidth];
                    affine.Input.Add(Tensor(y + ".weights", parameters, p, layer.WeightCount, dims));
                    if (layer.ParameterCount > layer.WeightCount)
                    {
                        affine.Input.Add(Tensor(y + ".bias", parameters, p + layer.WeightCount, c, [c]));
                    }
                    if (dense)
                    {
                        affine.Attribute.Add(Int("transB", 1));
                        graph.Initializer.Add(new TensorProto
                        {
                            Name = y + ".shape",
                            DataType = (int)TensorProto.Types.DataType.Int64,
                            Dims = { 4 },
                            Int64Data = { 0, c, 1, 1 }
                        });
                        Node("Reshape", y, y + ".vector", y + ".shape");
                    }
                    else
                    {
                        affine.Attribute.Add(Int("group", layer.Groups));
                        affine.Attribute.Add(Ints("pads", pad, pad, pad, pad));
                        affine.Attribute.Add(Ints("strides", layer.Stride, layer.Stride));
                    }
                    break;
                case Operation.BatchNorm:
                    var norm = Node("BatchNormalization", y, x,
                        Tensor(y + ".scale", parameters, p, c, [c]),
                        Tensor(y + ".offset", parameters, p + c, c, [c]),
                        Tensor(y + ".mean", stats, s, c, [c]),
                        Tensor(y + ".variance", stats, s + c, c, [c]));
                    norm.Attribute.Add(new AttributeProto { Name = "epsilon", Type = AttributeType.Float, F = layer.Epsilon });
                    s += 4 * c;
                    break;
                case Operation.AveragePool:
                case Operation.MaxPool:
                    var pool = Node(layer.Op.ToString(), y, x);
                    pool.Attribute.Add(Ints("kernel_shape", layer.KernelHeight, layer.KernelWidth));
                    pool.Attribute.Add(Ints("strides", layer.KernelHeight, layer.KernelWidth));
                    break;
                case Operation.Add:
                    Node("Add", y, x, names[layer.Skip!]);
                    break;
                case Operation.Concat:
                    Node("Concat", y, x, names[layer.Skip!]).Attribute.Add(Int("axis", 1));
                    break;
                case Operation.Dropout:
                    y = x;
                    break;
                case Operation.Swish:
                    Node("Sigmoid", y + ".gate", x);
                    Node("Mul", y, x, y + ".gate");
                    break;
                case Operation.ReLU:
                case Operation.Sigmoid:
                    Node(layer.Op == Operation.ReLU ? "Relu" : "Sigmoid", y, x);
                    break;
                default:
                    throw new NotSupportedException(layer.Op.ToString());
            }
            names.Add(layer, y);
            p += layer.ParameterCount;
        }
        var classify = _plan.Loss == VisionLoss.CrossEntropy;
        Node("Flatten", classify ? "logits" : "predictions", names[_plan.Layers[^1]]);
        if (classify)
        {
            Node("Softmax", "predictions", "logits");
        }
        var model = new ModelProto
        {
            IrVersion = 8,
            Graph = graph,
            ProducerName = "CudaSharp.Vision",
            OpsetImport = { new OperatorSetIdProto { Version = 17 } }
        };
        model.WriteTo(destination);

        NodeProto Node(string op, string name, params string[] inputs)
        {
            var node = new NodeProto { Name = name, OpType = op, Input = { inputs }, Output = { name } };
            graph.Node.Add(node);
            return node;
        }

        string Tensor(string name, float[] data, int start, int count, long[] shape)
        {
            graph.Initializer.Add(new TensorProto
            {
                Name = name,
                Dims = { shape },
                DataType = (int)TensorProto.Types.DataType.Float,
                RawData = ByteString.CopyFrom(MemoryMarshal.AsBytes(data.AsSpan(start, count)))
            });
            return name;
        }

        static AttributeProto Int(string name, int i) => new() { Name = name, Type = AttributeType.Int, I = i };
        static AttributeProto Ints(string name, params long[] values) =>
            new() { Name = name, Type = AttributeType.Ints, Ints = { values } };

        static ValueInfoProto Value(string name, params int[] sizes)
        {
            var shape = new TensorShapeProto { Dim = { new TensorShapeProto.Types.Dimension { DimParam = "batch" } } };
            foreach (var size in sizes)
            {
                shape.Dim.Add(new TensorShapeProto.Types.Dimension { DimValue = size });
            }
            var tensor = new TypeProto.Types.Tensor { ElemType = (int)TensorProto.Types.DataType.Float, Shape = shape };
            return new() { Name = name, Type = new TypeProto { TensorType = tensor } };
        }
    }
}
