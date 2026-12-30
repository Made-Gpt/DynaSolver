from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .contract import Trajectory, inspect_manifest, ordered_point_indices
from .data import load_transition
from .disk_cache import DiskTrajectoryCache
from .normalization import StateNormalizer


class G1OneStepDataset(Dataset):
    """One-step transitions under the frozen multi-baseline contract.

    A transition exposes both the legacy merged ``target_state``/``loss_mask``
    and the senior split supervision (``volume_target``/``volume_mask`` and
    ``surface_target``/``surface_mask``) so the runner can train with the
    Balanced Relative L2 on both regions separately.
    """

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        normalizer: StateNormalizer,
        cache_trajectories: bool = False,
        disk_cache_dir: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.trajectories = [
            item for item in inspect_manifest(manifest, validate_values=False) if item.split == split
        ]
        if not self.trajectories:
            raise ValueError(f"unknown or empty split: {split}")
        self.normalizer = normalizer
        self.cache_trajectories = cache_trajectories
        if disk_cache_dir is not None and normalizer.source_path is None:
            raise ValueError("disk cache requires a normalizer loaded from its JSON source path")
        self.disk_cache = (
            DiskTrajectoryCache(disk_cache_dir, self.manifest_path, normalizer.source_path)
            if disk_cache_dir is not None
            else None
        )
        self._cache: dict[str, dict[str, torch.Tensor]] = {}
        if cache_trajectories:
            for trajectory in self.trajectories:
                self._cache[trajectory.trajectory_id] = self._read_trajectory(trajectory)
        self.samples = [
            (trajectory, time_index)
            for trajectory in self.trajectories
            for time_index in range(trajectory.frames - 1)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        trajectory, time_index = self.samples[index]
        if self.cache_trajectories or self.disk_cache is not None:
            cached = (
                self._cache[trajectory.trajectory_id]
                if self.cache_trajectories
                else self.disk_cache.arrays(trajectory)
            )
            return {
                "query_xyz": cached["query_xyz"],
                "static_fx": cached["static_fx"][time_index + 1],
                "previous_state": cached["state"][time_index],
                "boundary_feat": cached["boundary_feat"][time_index],
                "target_state": cached["state"][time_index + 1],
                "loss_mask": cached["loss_mask"][time_index + 1],
                "volume_target": cached["volume_state"][time_index + 1],
                "volume_mask": cached["volume_mask"][time_index + 1],
                "surface_target": cached["surface_state"][time_index + 1],
                "surface_mask": cached["surface_mask"][time_index + 1],
                "loss_weight": cached["loss_weight"],
                "trajectory_id": trajectory.trajectory_id,
                "time_index": time_index,
            }

        transition = load_transition(trajectory, time_index, self.normalizer)
        return {
            "query_xyz": torch.from_numpy(transition.query_xyz),
            "static_fx": torch.from_numpy(transition.static_fx),
            "previous_state": torch.from_numpy(transition.previous_state),
            "boundary_feat": torch.from_numpy(transition.boundary_feat),
            "target_state": torch.from_numpy(transition.target_state),
            "loss_mask": torch.from_numpy(transition.loss_mask),
            "volume_target": torch.from_numpy(transition.volume_target),
            "volume_mask": torch.from_numpy(transition.volume_mask),
            "surface_target": torch.from_numpy(transition.surface_target),
            "surface_mask": torch.from_numpy(transition.surface_mask),
            "loss_weight": torch.from_numpy(transition.loss_weight),
            "trajectory_id": trajectory.trajectory_id,
            "time_index": time_index,
        }

    def trajectory_arrays(self, trajectory: Trajectory) -> dict[str, torch.Tensor]:
        """Load one complete trajectory for sequential autoregressive rollout."""
        if self.cache_trajectories:
            return self._cache[trajectory.trajectory_id]
        if self.disk_cache is not None:
            arrays = self.disk_cache.arrays(trajectory)
            return {name: torch.from_numpy(np.array(value, copy=True)) for name, value in arrays.items()}
        return self._read_trajectory(trajectory)

    def _read_trajectory(self, trajectory: Trajectory) -> dict[str, torch.Tensor]:
        import h5py

        with h5py.File(trajectory.hdf5_path, "r") as handle:
            indices = ordered_point_indices(trajectory)
            query_xyz = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)[indices]
            static_fx = np.asarray(handle["static_fx"], dtype=np.float32)[:, indices]
            boundary_feat = np.asarray(handle["boundary_feat"], dtype=np.float32)[:, indices]
            raw_state = np.asarray(handle["state_raw"], dtype=np.float32)[:, indices]
            valid = np.asarray(handle["valid_mask"], dtype=bool)[:, indices]
            fluid = np.asarray(handle["fluid_mask"], dtype=bool)[:, indices]
            volume_state = np.asarray(handle["volume_state_raw"], dtype=np.float32).reshape(
                trajectory.frames, trajectory.points, trajectory.state_dim
            )[:, indices]
            volume_fluid = np.asarray(handle["volume_fluid_mask"], dtype=np.uint8).reshape(
                trajectory.frames, trajectory.points
            )[:, indices].astype(bool)
            surface_flat = np.asarray(handle["surface_mask_flat"], dtype=np.uint8)[:, indices].astype(bool)
            surface_state = np.asarray(handle["surface_state_raw"], dtype=np.float32).reshape(
                trajectory.frames, trajectory.points, trajectory.state_dim
            )[:, indices]
            base_weight = np.asarray(handle["loss_weight"], dtype=np.float32)[indices]

        state_mask = valid  # fluid | surface
        volume_mask = volume_fluid & ~surface_flat & np.isfinite(volume_state).all(axis=-1)
        surface_mask = surface_flat & np.isfinite(surface_state).all(axis=-1)
        loss_mask = valid & fluid

        state = np.zeros_like(raw_state, dtype=np.float32)
        state[state_mask] = self.normalizer.encode(
            raw_state[state_mask], u_ref_m_per_s=trajectory.speed_m_per_s
        )
        vol = np.zeros_like(volume_state, dtype=np.float32)
        vol[volume_mask] = self.normalizer.encode(
            volume_state[volume_mask], u_ref_m_per_s=trajectory.speed_m_per_s
        )
        sur = np.zeros_like(surface_state, dtype=np.float32)
        sur[surface_mask] = self.normalizer.encode(
            surface_state[surface_mask], u_ref_m_per_s=trajectory.speed_m_per_s
        )

        return {
            "query_xyz": torch.from_numpy(query_xyz),
            "static_fx": torch.from_numpy(static_fx),
            "boundary_feat": torch.from_numpy(boundary_feat),
            "state": torch.from_numpy(state),
            "state_mask": torch.from_numpy(state_mask),
            "volume_state": torch.from_numpy(vol),
            "volume_mask": torch.from_numpy(volume_mask),
            "surface_state": torch.from_numpy(sur),
            "surface_mask": torch.from_numpy(surface_mask),
            "loss_mask": torch.from_numpy(loss_mask),
            "loss_weight": torch.from_numpy(base_weight),
        }
