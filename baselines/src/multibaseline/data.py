from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .contract import Trajectory, ordered_point_indices
from .normalization import StateNormalizer


@dataclass(frozen=True)
class Transition:
    query_xyz: np.ndarray
    static_fx: np.ndarray
    previous_state: np.ndarray
    boundary_feat: np.ndarray
    target_state: np.ndarray
    loss_mask: np.ndarray
    loss_weight: np.ndarray
    volume_target: np.ndarray
    volume_mask: np.ndarray
    surface_target: np.ndarray
    surface_mask: np.ndarray


def load_transition(
    trajectory: Trajectory,
    time_index: int,
    normalizer: StateNormalizer,
) -> Transition:
    if not 0 <= time_index < trajectory.frames - 1:
        raise IndexError(time_index)
    indices = ordered_point_indices(trajectory)
    traj_u_ref = trajectory.speed_m_per_s
    with h5py.File(trajectory.hdf5_path, "r") as handle:
        query_xyz = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)[indices]
        static_fx = np.asarray(handle["static_fx"][time_index + 1], dtype=np.float32)[indices]
        boundary_feat = np.asarray(handle["boundary_feat"][time_index], dtype=np.float32)[indices]
        raw_previous = np.asarray(handle["state_raw"][time_index], dtype=np.float32)[indices]
        raw_target = np.asarray(handle["state_raw"][time_index + 1], dtype=np.float32)[indices]
        # Model input covers every cell that carries a usable value: fluid OR
        # surface (state_raw has already been filled with surface values on
        # surface cells).  This lets the surface region be supervised.
        previous_active = np.asarray(handle["valid_mask"][time_index], dtype=bool)[indices]
        loss_mask = (
            np.asarray(handle["valid_mask"][time_index + 1], dtype=bool)[indices]
            & np.asarray(handle["fluid_mask"][time_index + 1], dtype=bool)[indices]
        )
        # --- split volume / surface supervision (senior grid_vol_surf_masks.py) ---
        volume_state = np.asarray(handle["volume_state_raw"][time_index + 1], dtype=np.float32).reshape(
            trajectory.points, trajectory.state_dim
        )[indices]
        volume_fluid = (
            np.asarray(handle["volume_fluid_mask"][time_index + 1], dtype=np.uint8)
            .reshape(trajectory.points)[indices]
            .astype(bool)
        )
        surface_flat = np.asarray(handle["surface_mask_flat"][time_index + 1], dtype=np.uint8)[indices].astype(bool)
        surface_state = np.asarray(handle["surface_state_raw"][time_index + 1], dtype=np.float32).reshape(
            trajectory.points, trajectory.state_dim
        )[indices]
        volume_mask = volume_fluid & ~surface_flat & np.isfinite(volume_state).all(axis=-1)
        surface_mask = surface_flat & np.isfinite(surface_state).all(axis=-1)
        base_weight = np.asarray(handle["loss_weight"], dtype=np.float32)[indices]

    previous_state = np.zeros((trajectory.points, trajectory.state_dim), dtype=np.float32)
    target_state = np.zeros_like(previous_state)
    volume_target = np.zeros_like(previous_state)
    surface_target = np.zeros_like(previous_state)
    if previous_active.any():
        previous_state[previous_active] = normalizer.encode(
            raw_previous[previous_active], u_ref_m_per_s=traj_u_ref
        )
    if loss_mask.any():
        target_state[loss_mask] = normalizer.encode(
            raw_target[loss_mask], u_ref_m_per_s=traj_u_ref
        )
    if volume_mask.any():
        volume_target[volume_mask] = normalizer.encode(
            volume_state[volume_mask], u_ref_m_per_s=traj_u_ref
        )
    if surface_mask.any():
        surface_target[surface_mask] = normalizer.encode(
            surface_state[surface_mask], u_ref_m_per_s=traj_u_ref
        )
    return Transition(
        query_xyz=np.ascontiguousarray(query_xyz),
        static_fx=np.ascontiguousarray(static_fx),
        previous_state=previous_state,
        boundary_feat=np.ascontiguousarray(boundary_feat),
        target_state=target_state,
        loss_mask=loss_mask,
        loss_weight=np.ascontiguousarray(base_weight.astype(np.float32)),
        volume_target=np.ascontiguousarray(volume_target),
        volume_mask=volume_mask,
        surface_target=np.ascontiguousarray(surface_target),
        surface_mask=surface_mask,
    )
