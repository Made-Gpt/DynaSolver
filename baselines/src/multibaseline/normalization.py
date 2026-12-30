from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class StateNormalizer:
    """Exact 4-channel G1 normalizer compatible with the reference contract."""

    def __init__(self, payload: dict) -> None:
        self.source_path: Path | None = None
        self.u_ref = float(payload["u_ref_m_per_s"])
        self.l_ref = float(payload["l_ref_m"])
        self.p_farfield = float(payload.get("p_farfield_kinematic", 0.0))
        self.mean = np.asarray(payload["mean"], dtype=np.float64)
        self.std = np.asarray(payload["std"], dtype=np.float64)
        floor = payload.get("balanced_rel_l2_floor", {})
        self.eps_u = float(floor.get("eps_u", 1.0e-8))
        self.eps_p = float(floor.get("eps_p", 1.0e-8))
        if self.mean.shape != (4,) or self.std.shape != (4,):
            raise ValueError("G1 baseline normalizer must contain four channels")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("normalizer statistics must be finite and positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "StateNormalizer":
        normalizer = cls(json.loads(Path(path).read_text(encoding="utf-8")))
        normalizer.source_path = Path(path)
        return normalizer

    def encode(self, raw: np.ndarray, *, u_ref_m_per_s: float | None = None) -> np.ndarray:
        value = np.asarray(raw, dtype=np.float64)
        if value.shape[-1] != 4:
            raise ValueError(f"expected four state channels, got {value.shape}")
        value = value.copy()
        u_ref = float(self.u_ref if u_ref_m_per_s is None else u_ref_m_per_s)
        value[..., :3] /= u_ref
        value[..., 3] = (raw[..., 3] - self.p_farfield) / (u_ref**2)
        return ((value - self.mean) / self.std).astype(np.float32)

    def decode(self, normalized: np.ndarray) -> np.ndarray:
        """Invert the z-score step only: z-score space -> dimensionless physical
        space (u* = u/U∞ for the first three channels, p* = p/U∞² for the last).

        This is the space in which Balanced Relative L2 and the official
        velocity/pressure/Overall relative-L2 metrics are defined.
        """
        value = np.asarray(normalized, dtype=np.float64)
        if value.shape[-1] != 4:
            raise ValueError(f"expected four state channels, got {value.shape}")
        return (value * self.std + self.mean).astype(np.float32)
