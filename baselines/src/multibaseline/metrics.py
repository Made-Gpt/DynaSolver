from __future__ import annotations

import numpy as np


def weighted_masked_mse(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    weight: np.ndarray,
) -> float:
    point_mse = np.mean(np.square(prediction - target), axis=-1)
    active_weight = np.asarray(weight, dtype=np.float64) * np.asarray(mask, dtype=np.float64)
    denominator = float(active_weight.sum())
    if denominator <= 0:
        raise ValueError("no positive supervised weight")
    return float(np.sum(point_mse * active_weight) / denominator)


def weighted_relative_l2(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    weight: np.ndarray,
) -> float:
    active_weight = (np.asarray(weight, dtype=np.float64) * np.asarray(mask, dtype=np.float64))[..., None]
    numerator = float(np.sum(active_weight * np.square(prediction - target)))
    denominator = float(np.sum(active_weight * np.square(target)))
    return float(np.sqrt(numerator / max(denominator, 1.0e-12)))


def _group_relative_l2(
    pred_phys: np.ndarray,
    tgt_phys: np.ndarray,
    active: np.ndarray,
    group: slice,
    eps: float,
) -> float:
    pred_g = pred_phys[..., group]
    tgt_g = tgt_phys[..., group]
    numerator = float(np.sum(active * np.square(pred_g - tgt_g)))
    denominator = float(np.sum(active * np.square(tgt_g)))
    return float(np.sqrt(numerator / max(denominator, eps)))


def relative_l2_breakdown(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    weight: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    eps: float = 1.0e-8,
) -> dict[str, float]:
    """De-normalised velocity / pressure / original-Overall / balanced Overall.

    ``prediction``/``target`` are in z-score space; both are mapped back to the
    dimensionless physical space (u* = u/U∞, p* = p/U∞²) with ``value*std+mean``.

    Returns:
      velocity  : ‖û*−u*‖₂/‖u*‖₂  (channels 0..2)
      pressure  : ‖p̂*−p*‖₂/‖p*‖₂  (channel 3)
      overall   : sqrt(‖Δu*‖²+‖Δp*‖²) / sqrt(‖u*‖²+‖p*‖²)  (original joint)
      balanced  : 0.5·velocity + 0.5·pressure  (document 2, transparent extra)
    """
    mean = np.asarray(mean, dtype=np.float64).reshape(1, 1, -1)
    std = np.asarray(std, dtype=np.float64).reshape(1, 1, -1)
    pred_phys = np.asarray(prediction, dtype=np.float64) * std + mean
    tgt_phys = np.asarray(target, dtype=np.float64) * std + mean
    active = (
        np.asarray(weight, dtype=np.float64) * np.asarray(mask, dtype=np.float64)
    )[..., None]
    velocity = _group_relative_l2(pred_phys, tgt_phys, active, slice(0, 3), eps)
    pressure = _group_relative_l2(pred_phys, tgt_phys, active, slice(3, 4), eps)
    overall = _group_relative_l2(pred_phys, tgt_phys, active, slice(0, 4), eps)
    return {
        "velocity": velocity,
        "pressure": pressure,
        "overall": overall,
        "balanced": 0.5 * velocity + 0.5 * pressure,
    }
