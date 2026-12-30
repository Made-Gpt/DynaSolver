"""Surface-query datasets over the shared stride-2 WaterLily cache.

The cache stores volume cells on the fixed 32x16x16 stride-2 lattice and a
per-frame padded surface point set.  Surface rows are re-voxelized per frame
in the qianrui grid64 schema and therefore carry no cross-frame material
identity.  Models whose native API can evaluate at arbitrary output query
coordinates (for example GINO) can still supervise the surface by treating
the t+1 surface point coordinates as output queries and the interpolated
surface field as their targets.  This module only builds those inputs and
does not import any vendor model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .normalization import StateNormalizer


@dataclass(frozen=True)
class SurfaceTrajectoryRecord:
    trajectory_id: str
    split: str
    hdf5_path: Path
    speed_m_per_s: float
    points: int
    frames: int
    state_dim: int


def _load_records(manifest: str | Path, split: str) -> list[SurfaceTrajectoryRecord]:
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    records: list[SurfaceTrajectoryRecord] = []
    for entry in payload["trajectories"]:
        if entry["split"] != split:
            continue
        records.append(
            SurfaceTrajectoryRecord(
                trajectory_id=str(entry["trajectory_id"]),
                split=str(entry["split"]),
                hdf5_path=Path(entry["hdf5_path"]),
                speed_m_per_s=float(entry.get("speed_m_per_s") or 8.0),
                points=int(entry["points"]),
                frames=int(entry["frames"]),
                state_dim=int(entry["state_dim"]),
            )
        )
    if not records:
        raise ValueError(f"manifest has no {split!r} trajectories")
    return records


class SurfaceQueryDataset(Dataset):
    """One-step transition samples with volume inputs and surface queries.

    Each item packs the volume state/conditions that the official GINO-style
    input GNO consumes plus a padded surface query/target block.  Surface
    validity is expressed by ``mask_surface``; padded rows are excluded from
    every loss.
    """

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        normalizer: StateNormalizer,
        *,
        volume_point_limit: int | None = None,
        surface_row_limit: int | None = None,
    ) -> None:
        self.records = _load_records(manifest, split)
        self.normalizer = normalizer
        self.volume_point_limit = volume_point_limit
        self.surface_row_limit = surface_row_limit
        self.samples = [
            (record, time_index)
            for record in self.records
            for time_index in range(record.frames - 1)
        ]
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        record, time_index = self.samples[index]
        arrays = self._arrays(record)
        next_time = time_index + 1
        point_count = record.points
        if self.volume_point_limit is not None:
            point_count = min(point_count, int(self.volume_point_limit))
        surface_count = arrays["surface_xyz_norm"].shape[1]
        if self.surface_row_limit is not None:
            surface_count = min(surface_count, int(self.surface_row_limit))

        valid = arrays["valid_mask"].astype(bool)
        fluid = arrays["fluid_mask"].astype(bool)
        mask_volume = (valid[next_time] & fluid[next_time])[:point_count]
        previous_state = arrays["vol_state_norm"][time_index, :point_count]
        static = arrays["static_fx"][next_time, :point_count]
        boundary = arrays["boundary_feat"][time_index, :point_count]
        features = np.concatenate(
            (
                previous_state,
                static[:, 3:4],
                boundary[:, 5:6],
                boundary[:, 2:5],
            ),
            axis=-1,
        )
        target_volume = arrays["vol_state_norm"][next_time, :point_count]

        surface_valid = arrays["surface_valid_mask"][next_time, :surface_count].astype(bool)
        surface_norm = arrays["surface_xyz_norm"][next_time, :surface_count]
        target_surface = arrays["surface_state_norm"][next_time, :surface_count]

        volume_weight = np.where(mask_volume, 1.0, 0.0).astype(np.float32)
        surface_weight = np.where(surface_valid, 1.0, 0.0).astype(np.float32)
        return {
            "xyz_volume": torch.from_numpy(np.ascontiguousarray(arrays["query_xyz"][:point_count])),
            "features": torch.from_numpy(np.ascontiguousarray(features)),
            "previous_volume": torch.from_numpy(np.ascontiguousarray(previous_state)),
            "target_volume": torch.from_numpy(np.ascontiguousarray(target_volume)),
            "mask_volume": torch.from_numpy(np.ascontiguousarray(mask_volume)),
            "weight_volume": torch.from_numpy(np.ascontiguousarray(volume_weight)),
            "xyz_surface": torch.from_numpy(np.ascontiguousarray(surface_norm)),
            "target_surface": torch.from_numpy(np.ascontiguousarray(target_surface)),
            "mask_surface": torch.from_numpy(np.ascontiguousarray(surface_valid)),
            "weight_surface": torch.from_numpy(np.ascontiguousarray(surface_weight)),
            "time_index": time_index,
            "trajectory_id": record.trajectory_id,
            "surface_points": int(surface_count),
        }

    def _arrays(self, record: SurfaceTrajectoryRecord) -> dict[str, np.ndarray]:
        if record.trajectory_id in self._cache:
            return self._cache[record.trajectory_id]
        with h5py.File(record.hdf5_path, "r") as handle:
            query_xyz = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)
            raw_state = np.asarray(handle["state_raw"], dtype=np.float32)
            valid_mask = np.asarray(handle["valid_mask"], dtype=bool)
            fluid_mask = np.asarray(handle["fluid_mask"], dtype=bool)
            static_fx = np.asarray(handle["static_fx"], dtype=np.float32)
            boundary_feat = np.asarray(handle["boundary_feat"], dtype=np.float32)
            surface_world = np.asarray(handle["surface_xyz_world_m"], dtype=np.float32)
            surface_state = np.asarray(handle["surface_state_raw"], dtype=np.float32)
            surface_valid = np.asarray(handle["surface_valid_mask"], dtype=bool)
            source_processed = Path(str(handle.attrs["source_processed_h5"]))

        safe_raw = np.nan_to_num(raw_state, nan=0.0, posinf=0.0, neginf=0.0)
        active = valid_mask & fluid_mask
        encoded = self.normalizer.encode(
            safe_raw, u_ref_m_per_s=record.speed_m_per_s
        )
        vol_state_norm = np.zeros_like(encoded, dtype=np.float32)
        vol_state_norm[active] = encoded[active]

        with h5py.File(source_processed, "r") as source:
            sim_points = np.asarray(source["volume_xyz_sim_m"], dtype=np.float64)
            rotation = np.asarray(source["sim_to_world_rotation"], dtype=np.float64)
        world_points = np.einsum("nc,dc->nd", sim_points, rotation)
        bounds_min = world_points.min(axis=0)
        bounds_max = world_points.max(axis=0)
        extent = np.maximum(bounds_max - bounds_min, 1.0e-8)
        surface_norm = np.clip(
            (surface_world.astype(np.float64) - bounds_min) / extent, 0.0, 1.0
        ).astype(np.float32)

        safe_surface = np.nan_to_num(
            surface_state, nan=0.0, posinf=0.0, neginf=0.0
        )
        surface_encoded = self.normalizer.encode(
            safe_surface, u_ref_m_per_s=record.speed_m_per_s
        )
        surface_state_norm = np.zeros_like(surface_encoded, dtype=np.float32)
        surface_state_norm[surface_valid] = surface_encoded[surface_valid]

        arrays = {
            "query_xyz": query_xyz,
            "vol_state_norm": vol_state_norm,
            "valid_mask": valid_mask,
            "fluid_mask": fluid_mask,
            "static_fx": static_fx,
            "boundary_feat": boundary_feat,
            "surface_xyz_norm": surface_norm,
            "surface_state_norm": surface_state_norm,
            "surface_valid_mask": surface_valid,
        }
        self._cache[record.trajectory_id] = arrays
        return arrays
