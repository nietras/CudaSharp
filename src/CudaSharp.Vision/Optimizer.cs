using System;

namespace CudaSharp.Vision;

/// <summary>Immutable update rule for a <see cref="VisionTrainer"/>. State belongs to each trainer,
/// so the same configuration can be used for independent models.</summary>
/// <remarks>The optimizer is specialized at <see href="https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html">graph</see>
/// creation. Learning rate and weight decay are supplied at each update.</remarks>
public abstract class Optimizer
{
    private protected Optimizer() { }

    internal abstract int StateBuffers { get; }

    internal virtual (float First, float Second) Corrections(int step) => (1, 1);
}

/// <summary>Bias-corrected Adam with decoupled weight decay and epsilon outside the square root.</summary>
/// <remarks>See <see href="https://arxiv.org/abs/1711.05101"/>.</remarks>
public sealed class AdamW : Optimizer
{
    internal static readonly AdamW Default = new();

    /// <summary>Configures first- and second-moment decay in [0, 1) and a positive numerical stabilizer.</summary>
    public AdamW(double beta1 = 0.9, double beta2 = 0.999, float epsilon = 1e-8f)
    {
        if (!(beta1 >= 0 && beta1 < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(beta1));
        }
        if (!(beta2 >= 0 && beta2 < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(beta2));
        }
        if (!(epsilon > 0 && float.IsFinite(epsilon)))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon));
        }
        Beta1 = beta1;
        Beta2 = beta2;
        Epsilon = epsilon;
    }

    public double Beta1 { get; }
    public double Beta2 { get; }
    public float Epsilon { get; }

    /// <summary>Describes the moment coefficients and stabilizer used by this update rule.</summary>
    public override string ToString() => $"AdamW(beta1={Beta1}, beta2={Beta2}, epsilon={Epsilon})";

    internal override int StateBuffers => 2;

    internal override (float First, float Second) Corrections(int step) =>
        ((float)(1 / (1 - Math.Pow(Beta1, step))), (float)(1 / (1 - Math.Pow(Beta2, step))));
}

/// <summary>Stochastic gradient descent with optional momentum or Nesterov acceleration.
/// Weight decay is an L2 gradient penalty applied before momentum.</summary>
/// <remarks>Uses the undampened convention in <see href="https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html"/>.</remarks>
public sealed class Sgd : Optimizer
{
    /// <summary>Configures momentum in [0, 1). Nesterov acceleration requires nonzero momentum.</summary>
    public Sgd(float momentum = 0, bool nesterov = false)
    {
        if (!(momentum >= 0 && momentum < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(momentum));
        }
        if (nesterov && momentum == 0)
        {
            throw new ArgumentException("Nesterov acceleration requires positive momentum.", nameof(nesterov));
        }
        Momentum = momentum;
        Nesterov = nesterov;
    }

    public float Momentum { get; }
    public bool Nesterov { get; }

    /// <summary>Describes the momentum and acceleration settings.</summary>
    public override string ToString() => $"SGD(momentum={Momentum}, nesterov={Nesterov})";

    internal override int StateBuffers => Momentum == 0 ? 0 : 1;
}
