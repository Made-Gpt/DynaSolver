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
