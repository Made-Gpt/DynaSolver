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
        previous_active = (
            np.asarray(handle["valid_mask"][time_index], dtype=bool)[indices]
            & np.asarray(handle["fluid_mask"][time_index], dtype=bool)[indices]
        )
        loss_mask = (
            np.asarray(handle["valid_mask"][time_index + 1], dtype=bool)[indices]
            & np.asarray(handle["fluid_mask"][time_index + 1], dtype=bool)[indices]
        )
        base_weight = np.asarray(handle["loss_weight"], dtype=np.float32)[indices]

    previous_state = np.zeros((trajectory.points, trajectory.state_dim), dtype=np.float32)
    target_state = np.zeros_like(previous_state)
    if previous_active.any():
        previous_state[previous_active] = normalizer.encode(
            raw_previous[previous_active], u_ref_m_per_s=traj_u_ref
        )
    if loss_mask.any():
        target_state[loss_mask] = normalizer.encode(
            raw_target[loss_mask], u_ref_m_per_s=traj_u_ref
        )
    return Transition(
        query_xyz=np.ascontiguousarray(query_xyz),
        static_fx=np.ascontiguousarray(static_fx),
        previous_state=previous_state,
        boundary_feat=np.ascontiguousarray(boundary_feat),
        target_state=target_state,
        loss_mask=loss_mask,
        loss_weight=np.where(loss_mask, base_weight, 0.0).astype(np.float32),
    )
