"""Canonical rich-sequence data contract for the 32^3 volume pipeline.

This module contains data validation and deterministic view construction only.
It deliberately does not import or reimplement any vendor model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


STATE_DIM = 4
VOLUME_SHAPE = (32, 32, 32)
VOLUME_POINTS = int(np.prod(VOLUME_SHAPE))


def _required(values: dict[str, np.ndarray], name: str) -> np.ndarray:
    value = values.get(name)
    if value is None:
        raise ValueError(f"rich sequence is missing {name}")
    return np.asarray(value)


def _optional(
    values: dict[str, np.ndarray],
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
    *,
    default: int | float | bool = 0,
) -> np.ndarray:
    value = values.get(name)
    if value is None:
        return np.full(shape, default, dtype=dtype)
    result = np.asarray(value, dtype=dtype)
    if result.shape != shape:
        raise ValueError(f"{name} shape={result.shape}, expected {shape}")
    return result


def _finite_or_masked(value: np.ndarray, mask: np.ndarray, name: str) -> None:
    finite = np.isfinite(value).all(axis=-1)
    if np.any(mask & ~finite):
        raise ValueError(f"{name} contains non-finite values at supervised entries")


@dataclass(frozen=True)
class PointView:
    """Flattened surface+volume view for point and graph models."""

    xyz: np.ndarray
    previous_state: np.ndarray
    conditioning: np.ndarray
    target_state: np.ndarray
    target_mask: np.ndarray
    point_type: np.ndarray
    source_index: np.ndarray


@dataclass(frozen=True)
class GridView:
    """Native 32^3 volume view for grid/operator models."""

    input: np.ndarray
    previous_state: np.ndarray
    target_state: np.ndarray
    target_mask: np.ndarray
    xyz: np.ndarray


@dataclass(frozen=True)
class GraphView:
    """Point view plus deterministic graph topology and edge geometry."""

    node_features: np.ndarray
    node_xyz: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray
    previous_state: np.ndarray
    target_state: np.ndarray
    target_mask: np.ndarray
    source_index: np.ndarray


@dataclass(frozen=True)
class RichSequenceSample:
    """Validated canonical sequence.

    The current contract is volume-only: volume points are a fixed 32^3
    world-space Cartesian lattice. Legacy surface fields remain optional for
    compatibility with earlier synthetic tests and OpenFOAM adapters.
    The four target channels are always ``[u, v, w, p]``.
    """

    sequence_id: str
    surface_id: np.ndarray
    surface_link_id: np.ndarray
    surface_triangle_id: np.ndarray
    surface_barycentric: np.ndarray
    surface_xyz: np.ndarray
    surface_state: np.ndarray
    surface_sdf: np.ndarray
    surface_boundary_velocity: np.ndarray
    surface_valid_mask: np.ndarray
    volume_id: np.ndarray
    volume_xyz: np.ndarray
    volume_state: np.ndarray
    volume_sdf: np.ndarray
    volume_fluid_mask: np.ndarray
    volume_boundary_velocity: np.ndarray
    volume_valid_mask: np.ndarray
    volume_nearest_link: np.ndarray
    volume_nearest_normal: np.ndarray
    edge_index: np.ndarray | None = None
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_npz(cls, path: str | Path, *, sequence_id: str | None = None) -> "RichSequenceSample":
        source = Path(path)
        with np.load(source, allow_pickle=False) as archive:
            values = {key: np.asarray(archive[key]) for key in archive.files}
        metadata = {}
        if "metadata_json" in values:
            metadata["metadata_json"] = str(values.pop("metadata_json"))
        return cls.from_arrays(
            sequence_id=sequence_id or source.stem,
            values=values,
            metadata=metadata,
        )

    @classmethod
    def from_hdf5(cls, path: str | Path, *, sequence_id: str | None = None) -> "RichSequenceSample":
        """Load the volume-only HDF5 form written by the WaterLily converter."""
        import h5py

        source = Path(path)
        with h5py.File(source, "r") as handle:
            values = {name: np.asarray(handle[name]) for name in handle if name in {
                "surface_xyz", "surface_state", "surface_sdf", "surface_boundary_velocity",
                "surface_valid_mask", "surface_id", "surface_link_id", "surface_triangle_id",
                "surface_barycentric", "volume_id", "volume_xyz", "volume_state", "volume_sdf",
                "volume_fluid_mask", "volume_boundary_velocity", "volume_valid_mask",
                "volume_nearest_link", "volume_nearest_normal", "edge_index",
            }}
            metadata = {}
            for key, value in handle.attrs.items():
                array = np.asarray(value)
                metadata[str(key)] = array.item() if array.ndim == 0 else array.tolist()
        return cls.from_arrays(
            sequence_id=sequence_id or source.stem,
            values=values,
            metadata=metadata,
        )

    @classmethod
    def from_arrays(
        cls,
        *,
        sequence_id: str,
        values: dict[str, np.ndarray],
        metadata: dict[str, Any] | None = None,
    ) -> "RichSequenceSample":
        volume_xyz = _required(values, "volume_xyz").astype(np.float32, copy=False)
        volume_state = _required(values, "volume_state").astype(np.float32, copy=False)
        if volume_xyz.shape != (*VOLUME_SHAPE, 3):
            raise ValueError(f"volume_xyz must be [32,32,32,3], got {volume_xyz.shape}")
        if volume_state.ndim != 5 or volume_state.shape[1:] != (*VOLUME_SHAPE, STATE_DIM):
            raise ValueError(f"volume_state must be [T,32,32,32,4], got {volume_state.shape}")
        frames = int(volume_state.shape[0])
        surface_xyz = np.asarray(
            values.get("surface_xyz", np.zeros((frames, 0, 3), dtype=np.float32)), dtype=np.float32
        )
        surface_state = np.asarray(
            values.get("surface_state", np.zeros((frames, 0, STATE_DIM), dtype=np.float32)), dtype=np.float32
        )
        if surface_xyz.ndim != 3 or surface_xyz.shape[-1] != 3:
            raise ValueError(f"surface_xyz must be [T,Ns,3], got {surface_xyz.shape}")
        if surface_state.shape != (*surface_xyz.shape[:2], STATE_DIM):
            raise ValueError(f"surface_state must be [T,Ns,4], got {surface_state.shape}")
        frames, surface_points = surface_xyz.shape[:2]
        if volume_state.shape[0] != frames:
            raise ValueError("surface and volume frame counts differ")
        volume_points = VOLUME_POINTS
        surface_sdf = _optional(values, "surface_sdf", (frames, surface_points, 1), np.float32)
        surface_boundary_velocity = _optional(
            values, "surface_boundary_velocity", (frames, surface_points, 3), np.float32
        )
        surface_valid_mask = _optional(
            values, "surface_valid_mask", (frames, surface_points), bool, default=True
        )
        volume_sdf = _optional(values, "volume_sdf", (frames, *VOLUME_SHAPE, 1), np.float32)
        volume_fluid_mask = _optional(
            values, "volume_fluid_mask", (frames, *VOLUME_SHAPE), bool, default=True
        )
        volume_boundary_velocity = _optional(
            values, "volume_boundary_velocity", (frames, *VOLUME_SHAPE, 3), np.float32
        )
        volume_valid_mask = _optional(
            values, "volume_valid_mask", (frames, *VOLUME_SHAPE), bool, default=True
        )
        volume_nearest_link = _optional(
            values, "volume_nearest_link", (frames, *VOLUME_SHAPE), np.int16, default=-1
        )
        volume_nearest_normal = _optional(
            values, "volume_nearest_normal", (frames, *VOLUME_SHAPE, 3), np.float32
        )
        surface_id = values.get("surface_id", np.arange(surface_points, dtype=np.int64))
        surface_link_id = values.get("surface_link_id", np.full(surface_points, -1, dtype=np.int64))
        surface_triangle_id = values.get(
            "surface_triangle_id", np.full(surface_points, -1, dtype=np.int64)
        )
        surface_barycentric = values.get(
            "surface_barycentric", np.zeros((surface_points, 3), dtype=np.float32)
        )
        volume_id = values.get("volume_id", np.arange(volume_points, dtype=np.int64).reshape(VOLUME_SHAPE))
        surface_id = np.asarray(surface_id)
        surface_link_id = np.asarray(surface_link_id, dtype=np.int64)
        surface_triangle_id = np.asarray(surface_triangle_id, dtype=np.int64)
        surface_barycentric = np.asarray(surface_barycentric, dtype=np.float32)
        volume_id = np.asarray(volume_id)
        if surface_id.shape != (surface_points,):
            raise ValueError(f"surface_id must be [Ns], got {surface_id.shape}")
        if surface_link_id.shape != (surface_points,):
            raise ValueError(f"surface_link_id must be [Ns], got {surface_link_id.shape}")
        if surface_triangle_id.shape != (surface_points,):
            raise ValueError(f"surface_triangle_id must be [Ns], got {surface_triangle_id.shape}")
        if surface_barycentric.shape != (surface_points, 3):
            raise ValueError(
                f"surface_barycentric must be [Ns,3], got {surface_barycentric.shape}"
            )
        if volume_id.shape != VOLUME_SHAPE:
            raise ValueError(f"volume_id must be [32,32,32], got {volume_id.shape}")
        edge_index = values.get("edge_index")
        if edge_index is not None:
            edge_index = np.asarray(edge_index, dtype=np.int64)
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"edge_index must be [2,E], got {edge_index.shape}")
        supervised_surface = surface_valid_mask
        supervised_volume = volume_valid_mask & volume_fluid_mask
        _finite_or_masked(surface_state, supervised_surface, "surface_state")
        _finite_or_masked(volume_state, supervised_volume, "volume_state")
        return cls(
            sequence_id=sequence_id,
            surface_id=np.ascontiguousarray(surface_id),
            surface_link_id=np.ascontiguousarray(surface_link_id),
            surface_triangle_id=np.ascontiguousarray(surface_triangle_id),
            surface_barycentric=np.ascontiguousarray(surface_barycentric),
            surface_xyz=np.ascontiguousarray(surface_xyz),
            surface_state=np.ascontiguousarray(surface_state),
            surface_sdf=np.ascontiguousarray(surface_sdf),
            surface_boundary_velocity=np.ascontiguousarray(surface_boundary_velocity),
            surface_valid_mask=np.ascontiguousarray(surface_valid_mask),
            volume_id=np.ascontiguousarray(volume_id),
            volume_xyz=np.ascontiguousarray(volume_xyz),
            volume_state=np.ascontiguousarray(volume_state),
            volume_sdf=np.ascontiguousarray(volume_sdf),
            volume_fluid_mask=np.ascontiguousarray(volume_fluid_mask),
            volume_boundary_velocity=np.ascontiguousarray(volume_boundary_velocity),
            volume_valid_mask=np.ascontiguousarray(volume_valid_mask),
            volume_nearest_link=np.ascontiguousarray(volume_nearest_link),
            volume_nearest_normal=np.ascontiguousarray(volume_nearest_normal),
            edge_index=edge_index,
            metadata=metadata or {},
        )

    @property
    def frames(self) -> int:
        return int(self.volume_state.shape[0])

    @property
    def surface_points(self) -> int:
        return int(self.surface_xyz.shape[1])

    def _volume_flat(self, value: np.ndarray, time_index: int) -> np.ndarray:
        return np.ascontiguousarray(value[time_index].reshape(VOLUME_POINTS, *value.shape[4:]))

    def point_view(self, time_index: int) -> PointView:
        if not 0 <= time_index < self.frames - 1:
            raise IndexError(time_index)
        # Geometry at t+1 is known from the prescribed robot motion. The
        # predicted CFD state remains the only unknown quantity.
        condition_time = time_index + 1
        surface_xyz = self.surface_xyz[condition_time]
        volume_xyz = self.volume_xyz.reshape(VOLUME_POINTS, 3)
        xyz = np.concatenate((surface_xyz, volume_xyz), axis=0)
        previous_state = np.concatenate(
            (self.surface_state[time_index], self._volume_flat(self.volume_state, time_index)),
            axis=0,
        )
        current_valid = np.concatenate(
            (
                self.surface_valid_mask[time_index],
                self._volume_flat(self.volume_valid_mask, time_index),
            ),
            axis=0,
        )
        current_fluid = np.concatenate(
            (
                np.zeros(self.surface_points, dtype=bool),
                self._volume_flat(self.volume_fluid_mask, time_index),
            ),
            axis=0,
        )
        target_valid = np.concatenate(
            (
                self.surface_valid_mask[condition_time],
                self._volume_flat(self.volume_valid_mask, condition_time),
            ),
            axis=0,
        )
        target_fluid = np.concatenate(
            (
                np.zeros(self.surface_points, dtype=bool),
                self._volume_flat(self.volume_fluid_mask, condition_time),
            ),
            axis=0,
        )
        sdf = np.concatenate(
            (self.surface_sdf[condition_time], self._volume_flat(self.volume_sdf, condition_time)),
            axis=0,
        )
        boundary_velocity = np.concatenate(
            (
                self.surface_boundary_velocity[condition_time],
                self._volume_flat(self.volume_boundary_velocity, condition_time),
            ),
            axis=0,
        )
        point_type = np.concatenate(
            (np.zeros(self.surface_points, dtype=np.float32), np.ones(VOLUME_POINTS, dtype=np.float32)),
            axis=0,
        )[:, None]
        conditioning = np.concatenate(
            (
                sdf,
                target_valid.astype(np.float32)[:, None],
                target_fluid.astype(np.float32)[:, None],
                boundary_velocity,
                point_type,
            ),
            axis=-1,
        )
        target_state = np.concatenate(
            (self.surface_state[time_index + 1], self._volume_flat(self.volume_state, time_index + 1)),
            axis=0,
        )
        target_mask = (target_valid & (~point_type[:, 0].astype(bool) | target_fluid))[:, None]
        previous_active = current_valid & (~(point_type[:, 0].astype(bool)) | current_fluid)
        previous_state = np.where(
            previous_active[:, None],
            previous_state,
            0.0,
        )
        target_state = np.where(target_mask, target_state, 0.0)
        source_index = np.concatenate(
            (
                np.stack((np.zeros(self.surface_points, dtype=np.int64), np.arange(self.surface_points)), axis=1),
                np.stack((np.ones(VOLUME_POINTS, dtype=np.int64), np.arange(VOLUME_POINTS)), axis=1),
            ),
            axis=0,
        )
        return PointView(
            xyz=np.ascontiguousarray(xyz),
            previous_state=np.ascontiguousarray(previous_state),
            conditioning=np.ascontiguousarray(conditioning),
            target_state=np.ascontiguousarray(target_state),
            target_mask=np.ascontiguousarray(target_mask),
            point_type=point_type[:, 0].astype(np.int64),
            source_index=source_index,
        )

    def grid_view(self, time_index: int) -> GridView:
        if not 0 <= time_index < self.frames - 1:
            raise IndexError(time_index)
        previous_mask = self.volume_valid_mask[time_index] & self.volume_fluid_mask[time_index]
        mask = self.volume_valid_mask[time_index + 1] & self.volume_fluid_mask[time_index + 1]
        previous_state = np.where(previous_mask[..., None], self.volume_state[time_index], 0.0)
        target_state = np.where(mask[..., None], self.volume_state[time_index + 1], 0.0)
        condition = np.concatenate(
            (
                previous_state,
                self.volume_sdf[time_index + 1],
                self.volume_fluid_mask[time_index + 1, ..., None].astype(np.float32),
                self.volume_boundary_velocity[time_index + 1],
            ),
            axis=-1,
        )
        return GridView(
            input=np.ascontiguousarray(condition),
            previous_state=np.ascontiguousarray(previous_state),
            target_state=np.ascontiguousarray(target_state),
            target_mask=np.ascontiguousarray(mask[..., None]),
            xyz=np.ascontiguousarray(self.volume_xyz),
        )

    def graph_view(self, time_index: int) -> GraphView:
        if self.edge_index is None:
            raise ValueError(
                "graph_view requires canonical edge_index; do not let each baseline invent a topology"
            )
        point = self.point_view(time_index)
        edge_index = np.asarray(self.edge_index, dtype=np.int64)
        node_count = point.xyz.shape[0]
        if edge_index.size and (edge_index.min() < 0 or edge_index.max() >= node_count):
            raise ValueError("edge_index references a node outside surface+volume point order")
        delta = point.xyz[edge_index[1]] - point.xyz[edge_index[0]]
        edge_features = np.concatenate((delta, np.linalg.norm(delta, axis=-1, keepdims=True)), axis=-1)
        node_features = np.concatenate((point.previous_state, point.conditioning), axis=-1)
        return GraphView(
            node_features=np.ascontiguousarray(node_features),
            node_xyz=point.xyz,
            edge_index=np.ascontiguousarray(edge_index),
            edge_features=np.ascontiguousarray(edge_features),
            previous_state=point.previous_state,
            target_state=point.target_state,
            target_mask=point.target_mask,
            source_index=point.source_index,
        )
