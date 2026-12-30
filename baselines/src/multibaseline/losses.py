"""Masked one-step losses and nondimensional rollout metrics."""

from __future__ import annotations

import torch


def weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Return the masked MSE (channel-mean, point-weighted)."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if mask.ndim != 2 or weight.shape != mask.shape:
        raise ValueError(
            "mask/weight must be [B,N] and share a shape; "
            f"got mask={tuple(mask.shape)} weight={tuple(weight.shape)}"
        )
    point_mse = prediction.sub(target).square().mean(dim=-1)
    active = weight.to(prediction.dtype) * mask.to(prediction.dtype)
    denominator = active.sum(dim=1)
    return (point_mse * active).sum(dim=1).div(denominator.clamp_min(1.0e-12)).mean()


def weighted_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Return per-sample relative L2 with linear energy weights."""
    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must share a shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    active = (weight * mask.to(weight.dtype)).unsqueeze(-1)
    numerator = (active * prediction.sub(target).square()).sum(dim=(1, 2))
    denominator = (active * target.square()).sum(dim=(1, 2))
    return torch.sqrt(numerator / denominator.clamp_min(eps))


def balanced_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    eps_u: float = 1.0e-8,
    eps_p: float = 1.0e-8,
) -> torch.Tensor:
    """Balanced velocity/pressure Relative L2.

    ``prediction`` and ``target`` are in z-score space.  Both are de-normalised
    back into the dimensionless physical space (u* = u/U∞, p* = p/U∞²) via
    ``value * std + mean`` before the two groups are compared with equal weight:

        L = 0.5·‖û*−u*‖₂ / ‖u*‖₂  +  0.5·‖p̂*−p*‖₂ / ‖p*‖₂

    ``mean``/``std`` are per-channel ``(4,)`` tensors (velocity u,v,w then p).
    Returns a per-sample tensor of shape ``[B]``; callers average as needed.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must share a shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    mean = mean.to(prediction.dtype).reshape(1, 1, -1)
    std = std.to(prediction.dtype).reshape(1, 1, -1)
    pred_phys = prediction * std + mean
    tgt_phys = target * std + mean
    active = (weight.to(prediction.dtype) * mask.to(prediction.dtype)).unsqueeze(-1)

    def group_error(pred_g: torch.Tensor, tgt_g: torch.Tensor, eps: float) -> torch.Tensor:
        num = (active * (pred_g - tgt_g)).square().sum(dim=(1, 2))
        den = (active * tgt_g).square().sum(dim=(1, 2))
        return torch.sqrt(num / den.clamp_min(eps))

    e_u = group_error(pred_phys[..., :3], tgt_phys[..., :3], eps_u)
    e_p = group_error(pred_phys[..., 3:], tgt_phys[..., 3:], eps_p)
    return 0.5 * e_u + 0.5 * e_p


def relative_l2_breakdown_torch(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """De-normalised velocity / pressure / overall / balanced per sample.

    Returns four ``[B]`` tensors in the dimensionless physical space:
    ``(velocity, pressure, overall, balanced)``.  ``overall`` is the original
    joint Relative L2; ``balanced`` is ``0.5*velocity + 0.5*pressure``.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must share a shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    mean = mean.to(prediction.dtype).reshape(1, 1, -1)
    std = std.to(prediction.dtype).reshape(1, 1, -1)
    pred_phys = prediction * std + mean
    tgt_phys = target * std + mean
    active = (weight.to(prediction.dtype) * mask.to(prediction.dtype)).unsqueeze(-1)

    def group_error(pred_g: torch.Tensor, tgt_g: torch.Tensor) -> torch.Tensor:
        num = (active * (pred_g - tgt_g)).square().sum(dim=(1, 2))
        den = (active * tgt_g).square().sum(dim=(1, 2))
        return torch.sqrt(num / den.clamp_min(eps))

    velocity = group_error(pred_phys[..., :3], tgt_phys[..., :3])
    pressure = group_error(pred_phys[..., 3:], tgt_phys[..., 3:])
    overall = group_error(pred_phys[..., :4], tgt_phys[..., :4])
    return velocity, pressure, overall, 0.5 * velocity + 0.5 * pressure
