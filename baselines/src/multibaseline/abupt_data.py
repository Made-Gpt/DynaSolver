"""Deterministic anchor/query packing for the WaterLily AB-UPT adapter."""

from __future__ import annotations

import numpy as np
import torch


def _complement(anchor_indices: np.ndarray, total: int) -> np.ndarray:
    mask = np.ones(total, dtype=bool)
    mask[anchor_indices] = False
    return np.flatnonzero(mask)


def prepare_abupt_sample(
    sample: dict[str, torch.Tensor],
    *,
    volume_anchor_stride: int = 32,
    max_surface_anchors: int = 128,
    max_geometry_points: int = 1024,
    max_geometry_supernodes: int = 256,
) -> dict[str, torch.Tensor | int]:
    """Build one AB-UPT geometry/anchor/query sample from a surface-query sample.

    Volume lattice points are split into a deterministic anchor subset and the
    complementary query set.  Valid surface points at t+1 are likewise split
    into anchors and queries.  ``volume_condition`` follows the volume
    anchor-then-query token order used by the official forward.
    """
    xyz_volume = sample["xyz_volume"]
    features = sample["features"]
    volume_points = int(xyz_volume.shape[0])
    volume_anchor_idx = np.arange(0, volume_points, int(volume_anchor_stride))
    if volume_anchor_idx.size == 0:
        volume_anchor_idx = np.array([0], dtype=np.int64)
    volume_query_idx = _complement(volume_anchor_idx, volume_points)

    surface_valid = sample["mask_surface"].numpy().astype(bool)
    surface_indices = np.flatnonzero(surface_valid)
    n_surface_valid = int(surface_indices.size)
    if n_surface_valid == 0:
        raise ValueError("sample has no valid surface points; cannot train AB-UPT surface branch")
    surface_anchor_count = min(int(max_surface_anchors), max(1, n_surface_valid // 2))
    surface_anchor_order = surface_indices[:surface_anchor_count]
    surface_query_order = surface_indices[surface_anchor_count:]

    geometry_order = surface_indices
    if geometry_order.size > int(max_geometry_points):
        step = int(np.ceil(geometry_order.size / int(max_geometry_points)))
        geometry_order = geometry_order[::step]
    supernode_count = min(int(max_geometry_supernodes), geometry_order.size)
    supernode_step = max(1, geometry_order.size // max(1, supernode_count))
    geometry_supernode_idx = np.arange(0, geometry_order.size, supernode_step, dtype=np.int64)

    volume_order = np.concatenate((volume_anchor_idx, volume_query_idx)).astype(np.int64)
    surface_order = np.concatenate((surface_anchor_order, surface_query_order)).astype(np.int64)
    volume_anchor_count = int(volume_anchor_idx.size)
    surface_anchor_count_out = int(surface_anchor_count)

    def index_rows(tensor: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
        return tensor[indices.tolist()]

    return {
        "geometry_position": index_rows(sample["xyz_surface"], geometry_order),
        "geometry_supernode_idx": torch.from_numpy(geometry_supernode_idx),
        "surface_anchor_position": index_rows(
            sample["xyz_surface"], surface_anchor_order
        ).unsqueeze(0),
        "surface_query_position": index_rows(
            sample["xyz_surface"], surface_query_order
        ).unsqueeze(0),
        "volume_anchor_position": index_rows(xyz_volume, volume_anchor_idx).unsqueeze(0),
        "volume_query_position": index_rows(xyz_volume, volume_query_idx).unsqueeze(0),
        "volume_condition": index_rows(features, volume_order).unsqueeze(0),
        "target_volume": index_rows(sample["target_volume"], volume_order),
        "mask_volume": index_rows(sample["mask_volume"], volume_order),
        "weight_volume": index_rows(sample["weight_volume"], volume_order),
        "target_surface": index_rows(sample["target_surface"], surface_order),
        "mask_surface": index_rows(sample["mask_surface"], surface_order),
        "weight_surface": index_rows(sample["weight_surface"], surface_order),
        "volume_anchor_count": volume_anchor_count,
        "surface_anchor_count": surface_anchor_count_out,
        "surface_query_count": int(surface_query_order.size),
        "volume_query_count": int(volume_query_idx.size),
        "geometry_point_count": int(geometry_order.size),
        "geometry_supernode_count": int(geometry_supernode_idx.size),
    }
