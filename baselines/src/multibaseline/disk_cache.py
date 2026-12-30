from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

from .contract import Trajectory, inspect_manifest, ordered_point_indices
from .normalization import StateNormalizer


CACHE_VERSION = "g1_ordered_normalized_npy_v2_speed_ref"
ARRAY_NAMES = ("query_xyz", "static_fx", "boundary_feat", "state", "loss_mask", "loss_weight")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_ordered_trajectory(
    trajectory: Trajectory,
    normalizer: StateNormalizer,
) -> dict[str, np.ndarray]:
    indices = ordered_point_indices(trajectory)
    with h5py.File(trajectory.hdf5_path, "r") as handle:
        query_xyz = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)[indices]
        static_fx = np.asarray(handle["static_fx"], dtype=np.float32)[:, indices]
        boundary_feat = np.asarray(handle["boundary_feat"], dtype=np.float32)[:, indices]
        raw_state = np.asarray(handle["state_raw"], dtype=np.float32)[:, indices]
        valid = np.asarray(handle["valid_mask"], dtype=bool)[:, indices]
        fluid = np.asarray(handle["fluid_mask"], dtype=bool)[:, indices]
        base_weight = np.asarray(handle["loss_weight"], dtype=np.float32)[indices]
    loss_mask = valid & fluid
    state = np.zeros_like(raw_state, dtype=np.float32)
    state[loss_mask] = normalizer.encode(
        raw_state[loss_mask], u_ref_m_per_s=trajectory.speed_m_per_s
    )
    return {
        "query_xyz": np.ascontiguousarray(query_xyz),
        "static_fx": np.ascontiguousarray(static_fx),
        "boundary_feat": np.ascontiguousarray(boundary_feat),
        "state": np.ascontiguousarray(state),
        "loss_mask": np.ascontiguousarray(loss_mask),
        "loss_weight": np.ascontiguousarray(
            np.where(loss_mask, base_weight[None, :], 0.0).astype(np.float32)
        ),
    }


def build_cache(
    manifest: str | Path,
    normalizer_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    manifest = Path(manifest)
    normalizer_path = Path(normalizer_path)
    output_dir = Path(output_dir)
    # A completed cache has already passed the full-value audit. Check its
    # contract first; only a cache build should rescan every HDF5 value.
    trajectories = inspect_manifest(manifest, validate_values=False)
    normalizer = StateNormalizer.from_json(normalizer_path)
    expected = {
        "cache_version": CACHE_VERSION,
        "manifest_sha256": _sha256_file(manifest),
        "normalizer_sha256": _sha256_file(normalizer_path),
        "subset_seed": 20260803,
        "trajectory_ids": [item.trajectory_id for item in trajectories],
    }
    complete_path = output_dir / "complete.json"
    if complete_path.is_file():
        existing = json.loads(complete_path.read_text(encoding="utf-8"))
        if existing != expected:
            raise ValueError("existing cache contract differs; choose a new cache directory")
        return {"status": "cache_hit", "output_dir": str(output_dir), "trajectories": len(trajectories)}
    inspect_manifest(manifest, validate_values=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("cache directory is incomplete; choose a new directory rather than reusing it")
    for trajectory in trajectories:
        temporary = output_dir / f".{trajectory.trajectory_id}.tmp"
        final = output_dir / trajectory.trajectory_id
        arrays = _read_ordered_trajectory(trajectory, normalizer)
        temporary.mkdir()
        try:
            for name, value in arrays.items():
                np.save(temporary / f"{name}.npy", value)
            _atomic_json(
                temporary / "trajectory.json",
                {
                    "trajectory_id": trajectory.trajectory_id,
                    "frames": trajectory.frames,
                    "points": trajectory.points,
                    "state_dim": trajectory.state_dim,
                    "arrays": list(ARRAY_NAMES),
                },
            )
            os.replace(temporary, final)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    _atomic_json(complete_path, expected)
    size_bytes = sum(path.stat().st_size for path in output_dir.rglob("*.npy"))
    return {
        "status": "built",
        "output_dir": str(output_dir),
        "trajectories": len(trajectories),
        "bytes": size_bytes,
    }


class DiskTrajectoryCache:
    """Memory-map an atomically completed, contract-validated G1 cache."""

    def __init__(self, root: str | Path, manifest: str | Path, normalizer_path: str | Path) -> None:
        self.root = Path(root)
        complete_path = self.root / "complete.json"
        if not complete_path.is_file():
            raise ValueError(f"cache has no completion marker: {self.root}")
        expected = {
            "cache_version": CACHE_VERSION,
            "manifest_sha256": _sha256_file(manifest),
            "normalizer_sha256": _sha256_file(normalizer_path),
            "subset_seed": 20260803,
            "trajectory_ids": [
                item.trajectory_id for item in inspect_manifest(manifest, validate_values=False)
            ],
        }
        actual = json.loads(complete_path.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError("disk cache contract does not match this run")
        self._arrays: dict[str, dict[str, np.ndarray]] = {}

    def arrays(self, trajectory: Trajectory) -> dict[str, np.ndarray]:
        cached = self._arrays.get(trajectory.trajectory_id)
        if cached is None:
            root = self.root / trajectory.trajectory_id
            metadata = json.loads((root / "trajectory.json").read_text(encoding="utf-8"))
            if (
                metadata["trajectory_id"] != trajectory.trajectory_id
                or metadata["frames"] != trajectory.frames
                or metadata["points"] != trajectory.points
                or metadata["state_dim"] != trajectory.state_dim
                or tuple(metadata["arrays"]) != ARRAY_NAMES
            ):
                raise ValueError(f"invalid cache metadata for {trajectory.trajectory_id}")
            cached = {name: np.load(root / f"{name}.npy", mmap_mode="r") for name in ARRAY_NAMES}
            expected_shapes = {
                "query_xyz": (trajectory.points, 3),
                "static_fx": (trajectory.frames, trajectory.points, 11),
                "boundary_feat": (trajectory.frames - 1, trajectory.points, 8),
                "state": (trajectory.frames, trajectory.points, trajectory.state_dim),
                "loss_mask": (trajectory.frames, trajectory.points),
                "loss_weight": (trajectory.frames, trajectory.points),
            }
            for name, shape in expected_shapes.items():
                if cached[name].shape != shape:
                    raise ValueError(f"cache {trajectory.trajectory_id}/{name} has wrong shape")
            self._arrays[trajectory.trajectory_id] = cached
        return cached
