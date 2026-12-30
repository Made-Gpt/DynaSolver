"""Volume sample plus a separate persistent-surface branch, for V1.

``PersistentGraphDataset`` packs volume and surface rows into a single node
list because graph baselines treat them as one big graph.  V1 keeps the two
domains apart: the model consumes the V0 volume contract and an independent
persistent surface token bank, and fuses them internally.

The volume half (including the volume-bbox-normalised surface world
coordinates) is inherited from ``PersistentGraphDataset``.  Only the fields
that no other consumer needs -- the persistent identity arrays and the
sim-frame pose -- are read here, cached per trajectory.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from .persistent_graph_dataset import PersistentGraphDataset


class PersistentSurfaceConditionDataset(PersistentGraphDataset):
    """One-step volume transitions conditioned on the persistent surface bank."""

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        normalizer,
        *,
        volume_point_limit: int | None = None,
        surface_point_limit: int | None = None,
        include_surface: bool = True,
        link_slots: int = 64,
        surface_mask_mode: str = "cfd_hit",
    ) -> None:
        super().__init__(
            manifest,
            split,
            normalizer,
            volume_point_limit=volume_point_limit,
            surface_point_limit=surface_point_limit,
            include_surface=include_surface,
        )
        self.link_slots = int(link_slots)
        if surface_mask_mode not in {"cfd_hit", "geometric"}:
            raise ValueError(
                "surface_mask_mode must be 'cfd_hit' or 'geometric', "
                f"got {surface_mask_mode!r}"
            )
        self.surface_mask_mode = surface_mask_mode
        self._surface_cache: dict[str, dict[str, np.ndarray]] = {}

    def __getitem__(self, index: int):
        record, time_index = self.samples[index]
        arrays = self._arrays(record)
        t = time_index
        t1 = time_index + 1
        nv = arrays["query_xyz"].shape[0]
        ns = arrays["surface_world_norm"].shape[1]
        if self.volume_point_limit is not None:
            nv = min(nv, int(self.volume_point_limit))
        if self.surface_point_limit is not None:
            ns = min(ns, int(self.surface_point_limit))
        if not self.include_surface:
            ns = 0

        valid_t = (arrays["valid_mask"][t, :nv] & arrays["fluid_mask"][t, :nv])
        valid_t1 = (arrays["valid_mask"][t1, :nv] & arrays["fluid_mask"][t1, :nv])
        # Keep invalid volume values at exactly zero so masked rows cannot leak NaNs.
        previous_state = np.where(
            valid_t[:, None], arrays["vol_state_norm"][t, :nv], 0.0
        ).astype(np.float32)
        target_state = np.where(
            valid_t1[:, None], arrays["vol_state_norm"][t1, :nv], 0.0
        ).astype(np.float32)

        surface = self._surface_arrays(record)
        sample = {
            "xyz": torch.from_numpy(np.ascontiguousarray(arrays["query_xyz"][:nv])),
            "static_fx": torch.from_numpy(np.ascontiguousarray(arrays["static_fx"][t1, :nv])),
            "boundary_feat": torch.from_numpy(np.ascontiguousarray(arrays["boundary_feat"][t, :nv])),
            "previous_state": torch.from_numpy(np.ascontiguousarray(previous_state)),
            "target_state": torch.from_numpy(np.ascontiguousarray(target_state)),
            "target_mask": torch.from_numpy(np.ascontiguousarray(valid_t1)),
            "weight": torch.from_numpy(np.ascontiguousarray(valid_t1.astype(np.float32))),
            "surface_xyz_world": torch.from_numpy(
                np.ascontiguousarray(arrays["surface_world_norm"][t, :ns])
            ),
            "surface_xyz_sim": torch.from_numpy(np.ascontiguousarray(surface["xyz_sim_norm"][t, :ns])),
            "surface_normal_world": torch.from_numpy(
                np.ascontiguousarray(arrays["surface_normal_world"][t, :ns])
            ),
            "surface_wall_velocity": torch.from_numpy(
                np.ascontiguousarray(arrays["surface_wall_velocity"][t, :ns])
            ),
            "surface_valid_mask": torch.from_numpy(
                np.ascontiguousarray(self._surface_mask(arrays, surface, t, ns).astype(np.float32))
            ),
            # Per-axis domain extent in metres: the same basis the parent uses to
            # normalise world coordinates, so a metric radius gate is possible.
            "xyz_extent": torch.from_numpy(np.ascontiguousarray(surface["world_extent"])),
            "surface_link_id": torch.from_numpy(np.ascontiguousarray(surface["link_id"][:ns])),
            "surface_tri_id": torch.from_numpy(np.ascontiguousarray(surface["tri_id"][:ns])),
            "surface_barycentric": torch.from_numpy(np.ascontiguousarray(surface["barycentric"][:ns])),
            "surface_local_xyz": torch.from_numpy(np.ascontiguousarray(surface["local_xyz"][:ns])),
            "surface_local_normal": torch.from_numpy(
                np.ascontiguousarray(surface["local_normal"][:ns])
            ),
            # V2 (PBLO) temporal conditions: the known rigid-body increment for
            # this transition plus the per-case wind condition.
            "pose_increment": torch.from_numpy(
                np.ascontiguousarray(self._pose_increment(surface, t))
            ),
            "wind_condition": torch.from_numpy(
                np.ascontiguousarray(
                    np.concatenate(
                        (arrays["wind_direction"].astype(np.float32), [np.float32(arrays["speed_norm"])])
                    )
                )
            ),
            "volume_count": int(nv),
            "surface_count": int(ns),
            "time_index": time_index,
            "trajectory_id": record.trajectory_id,
        }
        return sample

    @staticmethod
    def _pose_increment(surface: dict, frame: int) -> np.ndarray:
        """Robot-agnostic descriptor of the known pose increment t -> t+1.

        For every rigid link the relative transform ``T_(t+1) T_t^-1`` is
        reduced to its translation and rotation matrix, and the per-link
        descriptors are averaged so the descriptor has a fixed 12-d shape
        regardless of how many links the robot has.
        """
        transforms = surface.get("link_transform")
        if transforms is None or transforms.shape[0] <= frame + 1:
            return np.zeros(12, dtype=np.float32)
        current = transforms[frame].astype(np.float64)
        following = transforms[frame + 1].astype(np.float64)
        relative = np.einsum("lij,ljk->lik", following, np.linalg.inv(current))
        descriptor = np.concatenate(
            (relative[:, :3, 3], relative[:, :3, :3].reshape(relative.shape[0], 9)), axis=-1
        )
        return descriptor.mean(axis=0).astype(np.float32)

    def _surface_mask(self, arrays: dict, surface: dict, frame: int, ns: int) -> np.ndarray:
        """Validity mask for the surface conditioning.

        ``cfd_hit`` reproduces the cache's ``surface_valid_mask``, which is
        exactly ``isfinite(surface_state_raw)`` -- i.e. it is derived from the
        target-related field and only covers the wetted/interpolated part of the
        bank (13-20% on G1, 7-8% on H1).  ``geometric`` masks on the fields V1
        actually consumes, so every URDF material point conditions the volume.
        """
        if self.surface_mask_mode == "cfd_hit":
            return surface["valid_mask"][frame, :ns]
        return (
            np.isfinite(arrays["surface_world_norm"][frame, :ns]).all(axis=-1)
            & np.isfinite(arrays["surface_normal_world"][frame, :ns]).all(axis=-1)
            & np.isfinite(arrays["surface_wall_velocity"][frame, :ns]).all(axis=-1)
        )

    def _surface_arrays(self, record) -> dict[str, np.ndarray]:
        if record.trajectory_id in self._surface_cache:
            return self._surface_cache[record.trajectory_id]
        with h5py.File(record.hdf5_path, "r") as handle:
            link_id = np.asarray(handle["surface_link_id"], dtype=np.int64)
            tri_id = np.asarray(handle["surface_tri_id"], dtype=np.float32)
            barycentric = np.asarray(handle["surface_barycentric"], dtype=np.float32)
            local_xyz = np.asarray(handle["surface_local_xyz_m"], dtype=np.float32)
            local_normal = np.asarray(handle["surface_local_normal"], dtype=np.float32)
            xyz_sim = np.asarray(handle["surface_xyz_sim_m"], dtype=np.float32)
            valid_mask = np.asarray(handle["surface_valid_mask"], dtype=bool)
            link_transform = np.asarray(handle["link_transform"], dtype=np.float64)
            link_velocity = np.asarray(handle["link_velocity"], dtype=np.float32)
            source_processed = Path(str(handle.attrs["source_processed_h5"]))
        if int(link_id.max(initial=0)) >= self.link_slots:
            raise ValueError(
                f"{record.trajectory_id} uses surface link id {int(link_id.max())} "
                f"but only {self.link_slots} link slots are configured"
            )
        # Sim-frame surface coordinates are normalised by the sim-frame volume
        # bbox, mirroring how the parent normalises world coordinates.
        with h5py.File(source_processed, "r") as source:
            volume_sim = np.asarray(source["volume_xyz_sim_m"], dtype=np.float64)
            rotation = np.asarray(source["sim_to_world_rotation"], dtype=np.float64)
        bounds_min = volume_sim.min(axis=0)
        extent = np.maximum(volume_sim.max(axis=0) - bounds_min, 1.0e-8)
        xyz_sim_norm = np.clip((xyz_sim.astype(np.float64) - bounds_min) / extent, 0.0, 1.0)
        world_extent = np.ptp(np.einsum("nc,dc->nd", volume_sim, rotation), axis=0)
        arrays = {
            "link_id": link_id,
            "tri_id": tri_id,
            "barycentric": barycentric,
            "local_xyz": local_xyz,
            "local_normal": local_normal,
            "xyz_sim_norm": xyz_sim_norm.astype(np.float32),
            "valid_mask": valid_mask,
            "world_extent": world_extent.astype(np.float32),
            "link_transform": link_transform,
            "link_velocity": link_velocity,
        }
        self._surface_cache[record.trajectory_id] = arrays
        return arrays
