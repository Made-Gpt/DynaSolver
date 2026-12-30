"""Shared loss metrics in the qianrui runner's numerical caliber.

The qianrui DynamicTransolver runner reports one-step loss as the
per-sample average of the point-weighted, channel-mean MSE:

    point_mse[n] = mean_c (pred[n,c] - target[n,c])^2
    loss = mean_n (sum_n point_mse[n] * weight[n] * mask[n]
                   / sum_n weight[n] * mask[n])

All baselines in this workspace use this same scale when they import from
this module.  The factor-of-four difference versus official trainers that sum
over channels instead of averaging them is thereby removed.
"""

from __future__ import annotations

import torch


def qianrui_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Return the qianrui-caliber masked MSE (channel-mean, point-weighted)."""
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


def qianrui_weighted_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Qianrui-caliber relative L2: per-sample point-weighted error energy ratio."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    active = weight.to(prediction.dtype) * mask.to(prediction.dtype)
    numerator = (
        active.unsqueeze(-1) * prediction.sub(target).square()
    ).sum(dim=(1, 2))
    denominator = (active.unsqueeze(-1) * target.square()).sum(dim=(1, 2))
    return (numerator / denominator.clamp_min(1.0e-12)).mean()


def weighted_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Point-weighted relative L2, same caliber as qianrui's
    ``dynamic_cfd.training.weighted_relative_l2``:

        rel_l2[b] = sqrt( sum_n w*m*(pred-target)^2 / sum_n w*m*target^2 )

    Returned per batch sample (shape ``[B]``); callers average as needed.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must share a shape; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    active = (weight * mask.to(weight.dtype)).unsqueeze(-1)
    numerator = (active * prediction.sub(target).square()).sum(dim=(1, 2))
    denominator = (active * target.square()).sum(dim=(1, 2))
    return torch.sqrt(numerator / denominator.clamp_min(eps))
