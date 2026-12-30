"""Reader for qianrui's WaterLily ``grid64x32x32`` data.

The source files are kept read-only.  This adapter applies one deterministic
random volume point bank and preserves the per-frame surface arrays instead of
silently dropping them or pretending that they form a persistent surface bank.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


SOURCE_SCHEMA = "grid64x32x32_dense_surf_v1"
VOLUME_SHAPE = (64, 32, 32)
VOLUME_POINTS = int(np.prod(VOLUME_SHAPE))
STATE_DIM = 4


def stable_random_indices(
    total_points: int,
    subset_points: int,
    *,
    seed: int,
    point_bank_id: str,
) -> np.ndarray:
    """Match qianrui's stable random permutation contract."""
    material = f"{int(seed)}:{point_bank_id}:{int(total_points)}".encode("utf-8")
    stable_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    permutation = np.random.default_rng(stable_seed).permutation(total_points)
    return np.ascontiguousarray(permutation[:subset_points], dtype=np.int64)


@dataclass(frozen=True)
class QianruiGridSurfaceSample:
    """One validated qianrui grid case with a shared random volume bank."""

    sequence_id: str
    source_path: Path
    times: np.ndarray
    volume_xyz_sim: np.ndarray
    volume_state_raw: np.ndarray
    volume_fluid_mask: np.ndarray
    volume_indices: np.ndarray
    surface_xyz_sim: np.ndarray
    surface_state_raw: np.ndarray
    surface_valid_mask: np.ndarray
    n_surface: np.ndarray
    sim_to_world_rotation: np.ndarray
    metadata: dict[str, object]

    @classmethod
    def from_hdf5(
        cls,
        path: str | Path,
        *,
        subset_points: int = 32000,
        subset_seed: int = 20260826,
        point_bank_id: str = "g1_waterlily_grid64x32x32",
    ) -> "QianruiGridSurfaceSample":
        source = Path(path).resolve()
        with h5py.File(source, "r") as handle:
            if handle.attrs.get("schema_id") != SOURCE_SCHEMA:
                raise ValueError(
                    f"{source}: schema_id={handle.attrs.get('schema_id')!r}, "
                    f"expected {SOURCE_SCHEMA!r}"
                )
            required = (
                "volume_xyz_sim_m",
                "volume_state_raw",
                "volume_fluid_mask",
                "surface_xyz_sim_m",
                "surface_state_raw",
                "surface_valid_mask",
                "n_surface",
                "sim_to_world_rotation",
            )
            missing = [name for name in required if name not in handle]
            if missing:
                raise ValueError(f"{source}: missing datasets {missing}")
            volume_xyz = np.asarray(handle["volume_xyz_sim_m"], dtype=np.float32)
            volume_state = np.asarray(handle["volume_state_raw"], dtype=np.float32)
            volume_fluid = np.asarray(handle["volume_fluid_mask"], dtype=bool)
            surface_xyz = np.asarray(handle["surface_xyz_sim_m"], dtype=np.float32)
            surface_state = np.asarray(handle["surface_state_raw"], dtype=np.float32)
            surface_valid = np.asarray(handle["surface_valid_mask"], dtype=bool)
            n_surface = np.asarray(handle["n_surface"], dtype=np.int32)
            rotation = np.asarray(handle["sim_to_world_rotation"], dtype=np.float32)
            times = np.asarray(handle.get("times_s", np.arange(volume_state.shape[0])), dtype=np.float64)
            metadata = {
                str(key): (
                    np.asarray(value).item()
                    if np.asarray(value).ndim == 0
                    else np.asarray(value).tolist()
                )
                for key, value in handle.attrs.items()
            }

        if volume_xyz.shape != (VOLUME_POINTS, 3):
            raise ValueError(f"volume_xyz shape={volume_xyz.shape}, expected {(VOLUME_POINTS, 3)}")
        if volume_state.ndim != 5 or volume_state.shape[1:] != (*VOLUME_SHAPE, STATE_DIM):
            raise ValueError(
                f"volume_state shape={volume_state.shape}, "
                f"expected [T,{VOLUME_SHAPE[0]},{VOLUME_SHAPE[1]},{VOLUME_SHAPE[2]},4]"
            )
        frames = volume_state.shape[0]
        if volume_fluid.shape != (frames, *VOLUME_SHAPE):
            raise ValueError(f"volume_fluid_mask shape={volume_fluid.shape}")
        if surface_xyz.ndim != 3 or surface_xyz.shape[0] != frames or surface_xyz.shape[-1] != 3:
            raise ValueError(f"surface_xyz shape={surface_xyz.shape}")
        if surface_state.shape != (*surface_xyz.shape[:2], STATE_DIM):
            raise ValueError(f"surface_state shape={surface_state.shape}")
        if surface_valid.shape != surface_xyz.shape[:2] or n_surface.shape != (frames,):
            raise ValueError("surface validity/count shapes do not match")
        if times.shape != (frames,):
            raise ValueError(f"times shape={times.shape}, expected {(frames,)}")
        if rotation.shape != (3, 3):
            raise ValueError(f"sim_to_world_rotation shape={rotation.shape}")
        if not 0 < subset_points <= VOLUME_POINTS:
            raise ValueError(f"subset_points must be in [1, {VOLUME_POINTS}]")

        indices = stable_random_indices(
            VOLUME_POINTS,
            subset_points,
            seed=subset_seed,
            point_bank_id=point_bank_id,
        )
        flat_state = volume_state.reshape(frames, VOLUME_POINTS, STATE_DIM)
        flat_fluid = volume_fluid.reshape(frames, VOLUME_POINTS)
        selected_state = np.ascontiguousarray(flat_state[:, indices])
        selected_fluid = np.ascontiguousarray(flat_fluid[:, indices])
        volume_finite = np.isfinite(selected_state).all(axis=-1)
        selected_fluid &= volume_finite
        selected_state = np.nan_to_num(selected_state, copy=True)
        surface_finite = np.isfinite(surface_state).all(axis=-1)
        surface_valid = np.ascontiguousarray(surface_valid & surface_finite)
        surface_state = np.nan_to_num(surface_state, copy=True)
        metadata.update(
            {
                "source_schema": SOURCE_SCHEMA,
                "subset_points": int(subset_points),
                "subset_seed": int(subset_seed),
                "point_bank_id": point_bank_id,
                "surface_included": True,
                "surface_persistent_identity": False,
                "volume_masked_nonfinite_count": int((~volume_finite).sum()),
                "surface_masked_nonfinite_count": int((~surface_finite).sum()),
            }
        )
        return cls(
            sequence_id=str(metadata.get("case_id", source.stem)),
            source_path=source,
            times=np.ascontiguousarray(times),
            volume_xyz_sim=np.ascontiguousarray(volume_xyz[indices]),
            volume_state_raw=selected_state,
            volume_fluid_mask=selected_fluid,
            volume_indices=indices,
            surface_xyz_sim=np.ascontiguousarray(surface_xyz),
            surface_state_raw=np.ascontiguousarray(surface_state),
            surface_valid_mask=np.ascontiguousarray(surface_valid),
            n_surface=np.ascontiguousarray(n_surface),
            sim_to_world_rotation=np.ascontiguousarray(rotation),
            metadata=metadata,
        )

    @property
    def frames(self) -> int:
        return int(self.volume_state_raw.shape[0])

    @property
    def volume_points(self) -> int:
        return int(self.volume_indices.size)

    @property
    def surface_points_max(self) -> int:
        return int(self.surface_xyz_sim.shape[1])

    def volume_xyz_world(self) -> np.ndarray:
        return np.einsum("nc,dc->nd", self.volume_xyz_sim, self.sim_to_world_rotation)

    def surface_xyz_world(self) -> np.ndarray:
        return np.einsum("tnc,dc->tnd", self.surface_xyz_sim, self.sim_to_world_rotation)
