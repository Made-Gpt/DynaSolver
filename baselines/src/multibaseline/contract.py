from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


REQUIRED_DATASETS = {
    "boundary_feat": 3,
    "fluid_mask": 2,
    "loss_weight": 1,
    "nearest_normal": 3,
    "points_world_m": 2,
    "query_xyz_normalized": 2,
    "sdf": 2,
    "state_raw": 3,
    "static_fx": 3,
    "times": 1,
    "valid_mask": 2,
    "wall_velocity": 3,
}


@dataclass(frozen=True)
class Trajectory:
    trajectory_id: str
    split: str
    hdf5_path: Path
    points: int
    frames: int
    state_dim: int
    point_bank_id: str
    speed_m_per_s: float | None = None


def resolve_hdf5_path(manifest: str | Path, value: str | Path) -> Path:
    """Resolve relative paths next to the manifest, even when the CWD has a namesake."""
    path = Path(value)
    base = Path(manifest).resolve().parent
    if not path.is_absolute():
        return base / path
    if not path.is_file() and "datasets" in path.parts:
        return base.joinpath(*path.parts[path.parts.index("datasets"):])
    return path


def load_manifest(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema")
    trajectories = payload.get("trajectories")
    if not isinstance(trajectories, list) or not trajectories:
        raise ValueError("manifest has no trajectories")
    for row in trajectories:
        row["hdf5_path"] = str(resolve_hdf5_path(path, row["hdf5_path"]))
    return payload


def inspect_trajectory(entry: dict, *, validate_values: bool = True) -> Trajectory:
    path = Path(entry["hdf5_path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        missing = sorted(set(REQUIRED_DATASETS) - set(handle))
        if missing:
            raise ValueError(f"{path}: missing datasets {missing}")
        for name, rank in REQUIRED_DATASETS.items():
            if handle[name].ndim != rank:
                raise ValueError(f"{path}:{name} rank={handle[name].ndim}, expected {rank}")
        state = handle["state_raw"]
        frames, points, state_dim = map(int, state.shape)
        expected_points = int(entry.get("points", points))
        expected_frames = int(entry.get("frames", frames))
        if frames != expected_frames or points != expected_points or state_dim != 4:
            raise ValueError(
                f"{path}: state_raw shape={state.shape}, "
                f"expected ({expected_frames},{expected_points},4)"
            )
        if handle["boundary_feat"].shape != (expected_frames - 1, expected_points, 8):
            raise ValueError(f"{path}: boundary_feat shape={handle['boundary_feat'].shape}")
        if validate_values:
            for name in ("static_fx", "boundary_feat", "query_xyz_normalized"):
                sample = np.asarray(handle[name][...], dtype=np.float32)
                if not np.isfinite(sample).all():
                    raise ValueError(f"{path}:{name} contains non-finite values")
            # Solid or invalid points may carry NaNs in state_raw by design. Only
            # values eligible for supervised loss must be finite.
            state = np.asarray(handle["state_raw"][...], dtype=np.float32)
            valid = np.asarray(handle["valid_mask"][...], dtype=bool)
            state_finite = np.isfinite(state).all(axis=-1)
            if np.any(valid & ~state_finite):
                raise ValueError(f"{path}:state_raw has non-finite supervised values")
    return Trajectory(
        trajectory_id=str(entry["trajectory_id"]),
        split=str(entry["split"]),
        hdf5_path=path,
        points=points,
        frames=frames,
        state_dim=state_dim,
        point_bank_id=str(entry["point_bank_id"]),
        speed_m_per_s=(
            float(entry["speed_m_per_s"])
            if entry.get("speed_m_per_s") is not None
            else None
        ),
    )


def inspect_manifest(path: str | Path, *, validate_values: bool = True) -> list[Trajectory]:
    payload = load_manifest(path)
    trajectories = [inspect_trajectory(entry, validate_values=validate_values) for entry in payload["trajectories"]]
    splits = {item.split for item in trajectories}
    if splits not in ({"train", "validation"}, {"train", "validation", "test"}):
        raise ValueError(f"unexpected splits: {sorted(splits)}")
    expected_counts = payload.get("split_counts", {})
    for split, expected in expected_counts.items():
        actual = len([item for item in trajectories if item.split == split])
        if actual != int(expected):
            raise ValueError(f"{split} contract expects {expected} trajectories, got {actual}")
    return trajectories


def ordered_point_indices(trajectory: Trajectory, subset_seed: int = 20260803) -> np.ndarray:
    """Match the reference full-bank subset permutation exactly."""
    material = f"{int(subset_seed)}:{trajectory.point_bank_id}:{trajectory.points}".encode("utf-8")
    stable_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    return np.random.default_rng(stable_seed).permutation(trajectory.points)
