from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class VoxelMapper:
    """Deterministic trilinear bridge between a fixed point bank and voxels."""

    resolution: int
    corner_voxels: np.ndarray
    corner_weights: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray

    @classmethod
    def build(cls, points_world_m: np.ndarray, resolution: int = 16) -> "VoxelMapper":
        points = np.asarray(points_world_m, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be [N,3], got {points.shape}")
        if resolution < 4:
            raise ValueError("resolution must be >= 4")
        bounds_min = points.min(axis=0)
        bounds_max = points.max(axis=0)
        scaled = (points - bounds_min) / (bounds_max - bounds_min).clip(min=1.0e-12)
        scaled = np.clip(scaled * (resolution - 1), 0.0, resolution - 1)
        lower = np.floor(scaled).astype(np.int64)
        upper = np.minimum(lower + 1, resolution - 1)
        fraction = scaled - lower
        corners: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    ix = upper[:, 0] if x else lower[:, 0]
                    iy = upper[:, 1] if y else lower[:, 1]
                    iz = upper[:, 2] if z else lower[:, 2]
                    corners.append(ix * resolution * resolution + iy * resolution + iz)
                    weights.append(
                        (fraction[:, 0] if x else 1.0 - fraction[:, 0])
                        * (fraction[:, 1] if y else 1.0 - fraction[:, 1])
                        * (fraction[:, 2] if z else 1.0 - fraction[:, 2])
                    )
        return cls(
            resolution=resolution,
            corner_voxels=np.stack(corners, axis=1).astype(np.int64),
            corner_weights=np.stack(weights, axis=1).astype(np.float32),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
        )

    @property
    def voxel_count(self) -> int:
        return self.resolution**3

    def save(self, path: str | Path, points_world_m: np.ndarray) -> None:
        digest = hashlib.sha256(np.asarray(points_world_m, dtype=np.float32).tobytes()).hexdigest()
        np.savez_compressed(
            path,
            resolution=self.resolution,
            projection=np.asarray("trilinear_splat_v1"),
            corner_voxels=self.corner_voxels,
            corner_weights=self.corner_weights,
            bounds_min=self.bounds_min,
            bounds_max=self.bounds_max,
            point_sha256=digest,
        )

    @classmethod
    def load(cls, path: str | Path, points_world_m: np.ndarray) -> "VoxelMapper":
        payload = np.load(path)
        digest = hashlib.sha256(np.asarray(points_world_m, dtype=np.float32).tobytes()).hexdigest()
        if str(payload["point_sha256"]) != digest:
            raise ValueError("voxel mapper belongs to another point bank")
        if "corner_voxels" not in payload or str(payload["projection"]) != "trilinear_splat_v1":
            raise ValueError("mapper uses an obsolete projection; rebuild it with trilinear splatting")
        return cls(
            resolution=int(payload["resolution"]),
            corner_voxels=np.asarray(payload["corner_voxels"], dtype=np.int64),
            corner_weights=np.asarray(payload["corner_weights"], dtype=np.float32),
            bounds_min=np.asarray(payload["bounds_min"], dtype=np.float32),
            bounds_max=np.asarray(payload["bounds_max"], dtype=np.float32),
        )

    def point_to_voxel(self, value: torch.Tensor) -> torch.Tensor:
        """Map [B,N,C] values to [B,C,D,H,W] by trilinear splatting."""
        if value.ndim != 3:
            raise ValueError("value must have shape [B,N,C]")
        flat = value.new_zeros((value.shape[0], value.shape[2], self.voxel_count))
        corners = torch.as_tensor(self.corner_voxels, device=value.device)
        weights = torch.as_tensor(self.corner_weights, dtype=value.dtype, device=value.device)
        counts = value.new_zeros(self.voxel_count)
        point_value = value.permute(0, 2, 1)
        for corner_index in range(8):
            voxel = corners[:, corner_index]
            weight = weights[:, corner_index]
            flat.index_add_(2, voxel, point_value * weight.view(1, 1, -1))
            counts.index_add_(0, voxel, weight)
        sampled = flat / counts.clamp_min(1).view(1, 1, -1)
        r = self.resolution
        return sampled.reshape(value.shape[0], value.shape[2], r, r, r)

    def voxel_to_point(self, value: torch.Tensor) -> torch.Tensor:
        """Map [B,C,D,H,W] predictions back with trilinear point sampling."""
        if value.ndim != 5 or value.shape[-1] != self.resolution:
            raise ValueError("value must have shape [B,C,D,H,W] at mapper resolution")
        flat = value.reshape(value.shape[0], value.shape[1], -1)
        corners = torch.as_tensor(self.corner_voxels, device=value.device)
        weights = torch.as_tensor(self.corner_weights, dtype=value.dtype, device=value.device)
        point_value = value.new_zeros((value.shape[0], value.shape[1], corners.shape[0]))
        for corner_index in range(8):
            point_value += flat.index_select(2, corners[:, corner_index]) * weights[:, corner_index].view(1, 1, -1)
        return point_value.permute(0, 2, 1)
