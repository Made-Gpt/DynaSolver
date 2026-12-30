"""Combined persistent-surface + volume graph samples for node baselines.

The persistent cache stores volume cells on the fixed 32x16x16 stride-2
lattice and 8192 URDF surface points that keep the same row identity across
frames (link/tri/barycentric preserved).  A sample packs both domains into
one node list (volume rows first, then surface rows) with per-node positions,
previous/target states, masks and condition channels.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .normalization import StateNormalizer

# Baseline comparison contract: baselines do not receive ``boundary_feat``
# (8 channels: sdf(t), d(sdf), wall/boundary velocity xyz, fluid(t),
# fluid(t+1), dt).  ``static_fx`` is left untouched -- the geometry / wind
# channels and ``surface_mask`` stay, because they are not boundary
# conditions.
DROP_BOUNDARY_ENV = "MB_BASELINE_DROP_BOUNDARY"
GRID_SCHEMA_LAYOUT = "grid24_vol_surf"
CACHE_BYTES_ENV = "MB_DATASET_CACHE_BYTES"
# A packed trajectory is ~94 MB in memory (36 frames x 27648 cells), so the
# train split is ~20 GB.  Measured on the shared filesystem: re-reading all 216
# train trajectories costs ~46 s per epoch, i.e. a small cache only adds ~46 s
# per epoch while saving ~20 GB of RSS.  Raise MB_DATASET_CACHE_BYTES to
# 24_000_000_000 to keep the whole split resident (then a warm epoch reads ~1 s).
DEFAULT_CACHE_BYTES = int(os.environ.get(CACHE_BYTES_ENV, 8 * 1024**3))


def _drop_boundary_default() -> bool:
    return os.environ.get(DROP_BOUNDARY_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass(frozen=True)
class PersistentTrajectoryRecord:
    trajectory_id: str
    split: str
    hdf5_path: Path
    speed_m_per_s: float
    volume_points: int
    surface_points: int
    frames: int
    state_dim: int
    transition_time_indices: tuple[int, ...] | None = None


def _resolve_hdf5_path(manifest_path: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    base = manifest_path.resolve().parent
    if not p.is_absolute():
        cand = base / p
        if cand.is_file():
            return cand
        return cand
    # Fallback: remap legacy absolute paths ending in datasets/<robot>/<file>.h5
    parts = p.parts
    if "datasets" in parts:
        idx = parts.index("datasets")
        cand = base.joinpath(*parts[idx:])
        if cand.is_file():
            return cand
    return p


def _records(manifest: str | Path, split: str) -> list[PersistentTrajectoryRecord]:
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    records: list[PersistentTrajectoryRecord] = []
    for entry in payload["trajectories"]:
        if entry["split"] != split:
            continue
        records.append(
            PersistentTrajectoryRecord(
                trajectory_id=str(entry["trajectory_id"]),
                split=str(entry["split"]),
                hdf5_path=_resolve_hdf5_path(Path(manifest), str(entry["hdf5_path"])),
                speed_m_per_s=float(entry.get("speed_m_per_s") or 8.0),
                volume_points=int(entry["points"]),
                surface_points=int(entry.get("surface_point_count") or 0),
                frames=int(entry["frames"]),
                state_dim=int(entry["state_dim"]),
                transition_time_indices=(
                    tuple(int(item) for item in entry["transition_time_indices"])
                    if entry.get("transition_time_indices")
                    else None
                ),
            )
        )
    return records


def split_counts(manifest: str | Path) -> dict[str, int]:
    """Number of trajectories per split in a manifest."""
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for entry in payload["trajectories"]:
        key = str(entry["split"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def resolve_selection_split(
    manifest: str | Path,
    *,
    preferred: str = "validation",
    fallback: str = "test",
) -> str:
    """Pick the split used for checkpoint selection.

    The final experiment has no validation split at all, so the agreed rule is
    "select the best checkpoint on test".  Falling back silently would be worse
    than failing loudly, so the caller records whatever this returns.

    NOTE: selecting on test makes test a *selection* set; say so whenever these
    numbers are reported.
    """
    counts = split_counts(manifest)
    if counts.get(preferred, 0) > 0:
        return preferred
    if counts.get(fallback, 0) > 0:
        return fallback
    raise ValueError(
        f"manifest has neither {preferred!r} nor {fallback!r} trajectories "
        f"(found {sorted(counts)})"
    )


def iter_samples(
    dataset: "PersistentGraphDataset",
    indices,
    *,
    num_workers: int = 0,
    prefetch_factor: int = 2,
):
    """Yield ``dataset[i]`` for every i in ``indices``, in order.

    The trainers used to call ``dataset[i]`` inline, which makes the whole
    epoch CPU-bound on per-sample preparation (~40 ms/sample on the final
    dataset -> ~9 min/epoch).  With ``num_workers > 0`` the preparation moves
    into worker processes and overlaps with GPU compute; the *order and content*
    of the samples is unchanged, so gradients stay bit-identical.

    NOTE:每 worker 进程各持一份缓存，请把 ``MB_DATASET_CACHE_BYTES`` 调小
    （重读一遍全量数据只要 ~46 s，缓存小不会成为瓶颈）。
    """
    indices = list(indices)
    # Keep the caller's randomness but make it *trajectory*-level: with a
    # sample-level shuffle and a bounded cache almost every sample misses and
    # re-reads a ~94 MB trajectory (measured: 197 loads / 200 samples).  Grouping
    # samples by trajectory - ordered by first appearance, so the caller's
    # shuffle still decides which trajectory comes first - cuts that to one load
    # per trajectory (measured on the full split: ~7560 -> ~216 loads/epoch).
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        grouped: dict[int, list[int]] = {}
        for index in indices:
            grouped.setdefault(id(samples[index][0]), []).append(index)
        if len(grouped) > 1:
            indices = [index for group in grouped.values() for index in group]
    if int(num_workers) <= 0:
        for index in indices:
            yield dataset[index]
        return
    from torch.utils.data import DataLoader, Subset

    # h5py handles are not fork-safe: drop the parent's handles (and cache) so
    # every worker starts clean and opens its own.
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=None,
        shuffle=False,
        num_workers=int(num_workers),
        prefetch_factor=int(prefetch_factor),
        persistent_workers=False,
    )
    yield from loader


class TrajectoryGroupDataset(Dataset):
    """One index == one whole trajectory (a ``list`` of prepared samples).

    ``DataLoader`` hands indices to its workers round-robin, so with a flat
    per-transition index list every worker touches every trajectory: the
    36-frame payload (~30 MB on disk, ~82 MB in memory) gets decompressed once
    *per worker* even though a single decompression serves all 35 transitions.
    Grouping by trajectory moves the round-robin up to trajectory level - one
    trajectory -> one worker -> one decompression - while keeping the yielded
    sample sequence *identical* to ``iter_samples`` (same content, same order).
    """

    def __init__(self, dataset: "PersistentGraphDataset", indices=None) -> None:
        self.dataset = dataset
        source = range(len(dataset)) if indices is None else list(indices)
        groups: dict[str, list[int]] = OrderedDict()
        for index in source:
            record, _time_index = dataset.samples[int(index)]
            groups.setdefault(record.trajectory_id, []).append(int(index))
        self.groups: list[list[int]] = list(groups.values())

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, group_index: int) -> list[dict]:
        return [self.dataset[index] for index in self.groups[int(group_index)]]


def iter_sample_groups(
    dataset: "PersistentGraphDataset",
    indices,
    *,
    num_workers: int = 0,
    prefetch_factor: int = 2,
):
    """Like ``iter_samples`` but yields one ``list[sample]`` per trajectory."""
    grouped = TrajectoryGroupDataset(dataset, indices)
    if int(num_workers) <= 0:
        for group_index in range(len(grouped)):
            yield grouped[group_index]
        return
    from torch.utils.data import DataLoader

    # h5py handles are not fork-safe: drop the parent's handles (and cache) so
    # every worker starts clean and opens its own.
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
    loader = DataLoader(
        grouped,
        batch_size=1,
        shuffle=False,
        num_workers=int(num_workers),
        prefetch_factor=int(prefetch_factor),
        persistent_workers=False,
        collate_fn=lambda batch: batch[0],
    )
    yield from loader


def iter_batches(stream, batch_size: int):
    """Re-batch a stream of flat samples or of per-trajectory sample lists.

    Batching does not change the sample sequence, so gradients are unchanged;
    it only decides where the batch boundaries fall (trajectory boundaries can
    split a batch, exactly like before).
    """
    pending: list[dict] = []
    for item in stream:
        if isinstance(item, list):
            pending.extend(item)
        else:
            pending.append(item)
        while len(pending) >= batch_size:
            yield pending[:batch_size]
            pending = pending[batch_size:]
    if pending:
        yield pending


def sample_stream(
    dataset: "PersistentGraphDataset",
    indices,
    *,
    num_workers: int = 0,
    prefetch_factor: int = 2,
):
    """Trajectory-grouped sample stream (default), switchable for A/B timing.

    ``MB_GROUP_SAMPLER=0`` restores the previous flat stream so the two
    samplers can be timed back-to-back on identical work.
    """
    grouped = os.environ.get("MB_GROUP_SAMPLER", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if grouped:
        return iter_sample_groups(
            dataset, indices, num_workers=num_workers, prefetch_factor=prefetch_factor
        )
    return iter_samples(
        dataset, indices, num_workers=num_workers, prefetch_factor=prefetch_factor
    )


class PersistentGraphDataset(Dataset):
    """One-step node transitions over persistent surface + volume points."""

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        normalizer: StateNormalizer,
        *,
        volume_point_limit: int | None = None,
        surface_point_limit: int | None = None,
        include_surface: bool = True,
        drop_boundary: bool | None = None,
        cache_max_bytes: int | None = None,
        state_history: int = 1,
    ) -> None:
        self.records = _records(manifest, split)
        self.normalizer = normalizer
        self.volume_point_limit = volume_point_limit
        self.surface_point_limit = surface_point_limit
        self.include_surface = include_surface
        self.drop_boundary = (
            _drop_boundary_default() if drop_boundary is None else bool(drop_boundary)
        )
        # Per-trajectory payloads are ~94 MB each on the final dataset; caching
        # all 216 train trajectories would hold ~20 GB.  Keep a byte-budgeted
        # LRU instead (input tensors are cheap to re-read per epoch).
        if cache_max_bytes is None:
            cache_max_bytes = int(os.environ.get(CACHE_BYTES_ENV, DEFAULT_CACHE_BYTES))
        self.cache_max_bytes = max(int(cache_max_bytes), 0)
        # >1 returns previous_state as [H, N, C] (frames t-H+1..t, clamped at 0),
        # which is what the paper-faithful GNS history demands.
        self.state_history = max(int(state_history), 1)
        self._payloads: OrderedDict[str, tuple[dict[str, np.ndarray], int]] = OrderedDict()
        self._payload_bytes = 0
        # Re-opening an HDF5 file on the shared filesystem costs far more than
        # reading a frame, so keep a few handles hot.
        self._handles: OrderedDict[Path, h5py.File] = OrderedDict()
        self.max_open_handles = int(os.environ.get("MB_DATASET_OPEN_HANDLES", 16))
        self.samples = []
        for record in self.records:
            indices = (
                record.transition_time_indices
                if record.transition_time_indices is not None
                else tuple(range(record.frames - 1))
            )
            self.samples.extend((record, time_index) for time_index in indices)
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _payload_get(self, key: str) -> dict[str, np.ndarray] | None:
        hit = self._payloads.get(key)
        if hit is None:
            return None
        self._payloads.move_to_end(key)
        return hit[0]

    def _payload_put(self, key: str, payload: dict[str, np.ndarray]) -> None:
        size = sum(int(np.asarray(v).nbytes) for v in payload.values() if v is not None)
        self._payloads[key] = (payload, size)
        self._payload_bytes += size
        while self._payload_bytes > self.cache_max_bytes and len(self._payloads) > 1:
            _old_key, (_old, old_size) = self._payloads.popitem(last=False)
            self._payload_bytes -= old_size

    def _log_load(self, trajectory_id: str, kind: str = "grid") -> None:
        """Append one line per real decompression, for sampler A/B accounting.

        Enable with ``MB_DATASET_LOAD_STATS=/tmp/loads.csv``; each worker
        appends ``pid,kind,trajectory_id``.  Counting distinct (pid, traj)
        pairs tells you how many times a trajectory payload was decompressed.
        """
        path = os.environ.get("MB_DATASET_LOAD_STATS", "").strip()
        if not path:
            return
        try:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(f"{os.getpid()},{kind},{trajectory_id}\n")
        except OSError:
            pass

    def _open(self, path: Path) -> h5py.File:
        handle = self._handles.get(path)
        if handle is not None:
            self._handles.move_to_end(path)
            return handle
        handle = h5py.File(path, "r")
        self._handles[path] = handle
        while len(self._handles) > max(self.max_open_handles, 1):
            _old_path, old = self._handles.popitem(last=False)
            old.close()
        return handle

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        self._payloads.clear()
        self._payload_bytes = 0

    def __len__(self) -> int:
        return len(self.samples)

    def _is_grid_schema(self, record: PersistentTrajectoryRecord) -> bool:
        """True for the main-experiment packed schema (surface on the same grid)."""
        key = f"grid_schema:{record.trajectory_id}"
        if key not in self._cache:
            handle = self._open(record.hdf5_path)
            layout = str(handle.attrs.get("node_layout", ""))
            has_surface_rows = "surface_xyz_world_m" in handle
            self._cache[key] = {"value": layout == GRID_SCHEMA_LAYOUT or not has_surface_rows}
        return bool(self._cache[key]["value"])

    # ------------------------------------------------------------------
    # Grid schema (main-experiment node set)
    #
    # One packed H5 is ~94 MB, and a shuffled epoch touches every trajectory,
    # so caching whole files would need ~20 GB per trainer while caching a few
    # would thrash.  Read only the frames a sample actually needs instead
    # (~3 MB per sample) and keep a small byte-budgeted frame LRU on top.
    # ------------------------------------------------------------------
    GRID_FRAME_DATASETS = {
        "state": ("state_raw", np.float32),
        "valid": ("valid_mask", bool),
        "static": ("static_fx", np.float32),
        "boundary": ("boundary_feat", np.float32),
        "surface": ("surface_mask", bool),
    }

    def _grid_arrays(self, record: PersistentTrajectoryRecord) -> dict[str, np.ndarray]:
        """Whole-trajectory payload (fast path; ~0.45 s per file, LRU-cached)."""
        cached = self._payload_get(record.trajectory_id)
        if cached is not None:
            return cached
        self._log_load(record.trajectory_id)
        handle = self._open(record.hdf5_path)
        payload = {
            "xyz": np.asarray(handle["query_xyz_normalized"], dtype=np.float32),
            "state": np.asarray(handle["state_raw"], dtype=np.float32),
            "valid": np.asarray(handle["valid_mask"], dtype=bool),
            "static": np.asarray(handle["static_fx"], dtype=np.float32),
            "boundary": np.asarray(handle["boundary_feat"], dtype=np.float32),
            "surface": np.asarray(handle["surface_mask_flat"], dtype=bool),
            "loss_weight": np.asarray(handle["loss_weight"], dtype=np.float32),
            "volume_state": np.asarray(handle["volume_state_raw"], dtype=np.float32).reshape(
                record.frames, record.volume_points, 4
            ),
            "volume_fluid": np.asarray(handle["volume_fluid_mask"], dtype=np.uint8).reshape(
                record.frames, record.volume_points
            ).astype(bool),
            "surface_state": np.asarray(handle["surface_state_raw"], dtype=np.float32).reshape(
                record.frames, record.volume_points, 4
            ),
        }
        self._payload_put(record.trajectory_id, payload)
        return payload

    def _grid_frame(
        self, record: PersistentTrajectoryRecord, name: str, frame: int
    ) -> np.ndarray:
        key = f"{record.trajectory_id}|{name}|{frame}"
        hit = self._payload_get(key)
        if hit is not None:
            return hit["value"]
        dataset_name, dtype = self.GRID_FRAME_DATASETS[name]
        handle = self._open(record.hdf5_path)
        value = np.asarray(handle[dataset_name][frame], dtype=dtype)
        self._payload_put(key, {"value": value})
        return value

    def _grid_static_payload(
        self, record: PersistentTrajectoryRecord, name: str
    ) -> np.ndarray:
        key = f"{record.trajectory_id}|{name}|static"
        hit = self._payload_get(key)
        if hit is not None:
            return hit["value"]
        handle = self._open(record.hdf5_path)
        if name == "xyz":
            value = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)
        elif name == "loss_weight":
            value = np.asarray(handle["loss_weight"], dtype=np.float32)
        else:
            raise KeyError(name)
        self._payload_put(key, {"value": value})
        return value

    def _grid_item(
        self, record: PersistentTrajectoryRecord, time_index: int
    ) -> dict[str, torch.Tensor | int | str]:
        """Main-experiment node set: one row per 24x24x48 grid cell.

        Matches qianrui's contract exactly:
          - ``previous_state`` = normalised state at t, ``target_state`` at t+1
          - ``static_fx`` at t+1, ``boundary_feat`` at t
          - ``mask`` = valid(t+1), ``weight`` = HDF5 ``loss_weight``
            (= valid + 0.5*surface -> surface cells 1.5x, fluid 1.0x, solid 0)
        """
        t = int(time_index)
        t1 = t + 1
        arrays = self._grid_arrays(record)
        xyz = arrays["xyz"]
        n = xyz.shape[0]
        limit = self.volume_point_limit
        if limit is not None:
            n = min(n, int(limit))

        speed = record.speed_m_per_s
        prev_valid = arrays["valid"][t, :n]
        target_valid_full = arrays["valid"][t1, :n]
        weight = np.asarray(arrays["loss_weight"][:n], dtype=np.float32)
        # qianrui's contract: the per-node weight is the *static* HDF5
        # loss_weight (frame 0), and the loss mask is (that weight > 0) AND the
        # per-transition valid mask at t+1.
        target_valid = target_valid_full & (weight > 0.0)
        surface = arrays["surface"][t, :n]

        safe_target = np.where(
            target_valid[:, None],
            np.nan_to_num(arrays["state"][t1, :n], nan=0.0),
            0.0,
        )
        if self.state_history > 1:
            frames = []
            for offset in range(self.state_history - 1, -1, -1):
                f = max(0, t - offset)
                v = arrays["valid"][f, :n]
                safe = np.where(
                    v[:, None], np.nan_to_num(arrays["state"][f, :n], nan=0.0), 0.0
                )
                enc = np.asarray(self.normalizer.encode(safe, u_ref_m_per_s=speed), dtype=np.float32)
                enc[~v] = 0.0
                frames.append(enc)
            prev_norm = np.stack(frames, axis=0)          # [H, N, C]
        else:
            safe_prev = np.where(
                prev_valid[:, None],
                np.nan_to_num(arrays["state"][t, :n], nan=0.0),
                0.0,
            )
            prev_norm = np.asarray(self.normalizer.encode(safe_prev, u_ref_m_per_s=speed), dtype=np.float32)
            prev_norm[~prev_valid] = 0.0
        target_norm = np.asarray(self.normalizer.encode(safe_target, u_ref_m_per_s=speed), dtype=np.float32)
        target_norm[~target_valid] = 0.0

        # Senior split supervision: volume = fluid & ~surface & finite,
        # surface = surface & finite.  Never shared.
        surface_t1 = arrays["surface"][t1, :n]
        volume_state_t1 = arrays["volume_state"][t1, :n]
        volume_fluid_t1 = arrays["volume_fluid"][t1, :n]
        surface_state_t1 = arrays["surface_state"][t1, :n]
        volume_mask = volume_fluid_t1 & ~surface_t1 & np.isfinite(volume_state_t1).all(axis=-1)
        surface_mask = surface_t1 & np.isfinite(surface_state_t1).all(axis=-1)
        volume_target = np.zeros_like(volume_state_t1, dtype=np.float32)
        surface_target = np.zeros_like(surface_state_t1, dtype=np.float32)
        if volume_mask.any():
            volume_target[volume_mask] = self.normalizer.encode(
                volume_state_t1[volume_mask], u_ref_m_per_s=speed
            )
        if surface_mask.any():
            surface_target[surface_mask] = self.normalizer.encode(
                surface_state_t1[surface_mask], u_ref_m_per_s=speed
            )

        boundary = np.asarray(arrays["boundary"][t, :n], dtype=np.float32)
        if self.drop_boundary:
            boundary = np.zeros_like(boundary)

        node_type = np.where(surface, 0.0, 1.0).astype(np.float32)
        return {
            "trajectory_id": record.trajectory_id,
            "robot": record.trajectory_id.split("_")[0],
            "split": record.split,
            "current_frame": t,
            "xyz": torch.from_numpy(np.ascontiguousarray(xyz[:n])),
            "previous_state": torch.from_numpy(np.ascontiguousarray(prev_norm)),
            "target_state": torch.from_numpy(np.ascontiguousarray(target_norm)),
            "target_mask": torch.from_numpy(np.ascontiguousarray(target_valid)),
            "weight": torch.from_numpy(np.ascontiguousarray(weight)),
            "volume_target": torch.from_numpy(np.ascontiguousarray(volume_target)),
            "volume_mask": torch.from_numpy(np.ascontiguousarray(volume_mask)),
            "surface_target": torch.from_numpy(np.ascontiguousarray(surface_target)),
            "surface_mask": torch.from_numpy(np.ascontiguousarray(surface_mask)),
            "static_fx": torch.from_numpy(np.ascontiguousarray(arrays["static"][t1, :n])),
            "boundary_feat": torch.from_numpy(np.ascontiguousarray(boundary)),
            "node_type": torch.from_numpy(np.ascontiguousarray(node_type)),
            "volume_count": int((~surface).sum()),
            "surface_count": int(surface.sum()),
            "time_index": t,
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        record, time_index = self.samples[index]
        if self._is_grid_schema(record):
            return self._grid_item(record, time_index)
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
        total = nv + ns

        vol_valid_t = arrays["valid_mask"][t, :nv]
        vol_fluid_t = arrays["fluid_mask"][t, :nv]
        vol_valid_t1 = arrays["valid_mask"][t1, :nv]
        vol_fluid_t1 = arrays["fluid_mask"][t1, :nv]
        surface_finite_t = arrays["surface_finite"][t, :ns]
        surface_finite_t1 = arrays["surface_finite"][t1, :ns]

        prev_state = np.concatenate(
            (
                arrays["vol_state_norm"][t, :nv],
                arrays["surface_state_norm"][t, :ns],
            ),
            axis=0,
        )
        target_state = np.concatenate(
            (
                arrays["vol_state_norm"][t1, :nv],
                arrays["surface_state_norm"][t1, :ns],
            ),
            axis=0,
        )
        prev_valid = np.concatenate(
            ((vol_valid_t & vol_fluid_t)[:nv], surface_finite_t), axis=0
        )
        target_valid = np.concatenate(
            ((vol_valid_t1 & vol_fluid_t1)[:nv], (surface_finite_t & surface_finite_t1)),
            axis=0,
        )
        # Keep invalid values at exactly zero so masked rows cannot leak NaNs.
        prev_state = np.where(prev_valid[:, None], prev_state, 0.0).astype(np.float32)
        target_state = np.where(target_valid[:, None], target_state, 0.0).astype(np.float32)

        xyz = np.concatenate(
            (
                arrays["query_xyz"][:nv],
                arrays["surface_world_norm"][t, :ns],
            ),
            axis=0,
        )
        # static_fx and boundary_feat for volume come from the volume cache;
        # surface equivalents are constructed on the fly.
        static = np.concatenate(
            (
                arrays["static_fx"][t1, :nv],
                self._surface_static(arrays, t1, ns),
            ),
            axis=0,
        )
        boundary = np.concatenate(
            (
                arrays["boundary_feat"][t, :nv],
                self._surface_boundary(arrays, t, ns),
            ),
            axis=0,
        )
        if self.drop_boundary:
            # Baselines do not see boundary conditions; static_fx stays as-is.
            boundary = np.zeros_like(boundary)
        node_type = np.concatenate(
            (
                np.ones(nv, dtype=np.float32),
                np.zeros(ns, dtype=np.float32),
            ),
            axis=0,
        )
        weight = np.where(target_valid, 1.0, 0.0).astype(np.float32)
        return {
            "xyz": torch.from_numpy(np.ascontiguousarray(xyz)),
            "previous_state": torch.from_numpy(np.ascontiguousarray(prev_state)),
            "target_state": torch.from_numpy(np.ascontiguousarray(target_state)),
            "target_mask": torch.from_numpy(np.ascontiguousarray(target_valid)),
            "weight": torch.from_numpy(np.ascontiguousarray(weight)),
            "static_fx": torch.from_numpy(np.ascontiguousarray(static)),
            "boundary_feat": torch.from_numpy(np.ascontiguousarray(boundary)),
            "node_type": torch.from_numpy(np.ascontiguousarray(node_type)),
            "volume_count": int(nv),
            "surface_count": int(ns),
            "time_index": time_index,
            "trajectory_id": record.trajectory_id,
        }

    def _surface_static(self, arrays: dict, frame: int, ns: int) -> np.ndarray:
        result = np.zeros((ns, 11), dtype=np.float32)
        result[:, :3] = arrays["surface_world_norm"][frame, :ns]
        result[:, 4:7] = arrays["surface_normal_world"][frame, :ns]
        result[:, 7:10] = arrays["wind_direction"][None, :]
        result[:, 10] = arrays["speed_norm"]
        return result

    def _surface_boundary(self, arrays: dict, frame: int, ns: int) -> np.ndarray:
        result = np.zeros((ns, 8), dtype=np.float32)
        result[:, 2:5] = arrays["surface_wall_velocity"][frame, :ns]
        result[:, 7] = arrays["boundary_dt_scale"]
        return result

    def _arrays(self, record: PersistentTrajectoryRecord) -> dict[str, np.ndarray]:
        cached = self._payload_get(record.trajectory_id)
        if cached is not None:
            return cached
        if True:
            handle = self._open(record.hdf5_path)
            query_xyz = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)
            raw_state = np.asarray(handle["state_raw"], dtype=np.float32)
            valid_mask = np.asarray(handle["valid_mask"], dtype=bool)
            fluid_mask = np.asarray(handle["fluid_mask"], dtype=bool)
            static_fx = np.asarray(handle["static_fx"], dtype=np.float32)
            boundary_feat = np.asarray(handle["boundary_feat"], dtype=np.float32)
            surface_world = np.asarray(handle["surface_xyz_world_m"], dtype=np.float32)
            surface_state = np.asarray(handle["surface_state_raw"], dtype=np.float32)
            surface_normal = np.asarray(handle["surface_normal_world"], dtype=np.float32)
            surface_wall = np.asarray(
                handle["surface_wall_velocity_world"], dtype=np.float32
            )
            source_processed = Path(str(handle.attrs["source_processed_h5"]))

        active_volume = valid_mask & fluid_mask
        safe = np.nan_to_num(raw_state, nan=0.0, posinf=0.0, neginf=0.0)
        encoded_volume = self.normalizer.encode(safe, u_ref_m_per_s=record.speed_m_per_s)
        vol_state_norm = np.zeros_like(encoded_volume, dtype=np.float32)
        vol_state_norm[active_volume] = encoded_volume[active_volume]
        surface_finite = np.isfinite(surface_state).all(axis=-1)
        safe_surface = np.nan_to_num(surface_state, nan=0.0, posinf=0.0, neginf=0.0)
        encoded_surface = self.normalizer.encode(
            safe_surface, u_ref_m_per_s=record.speed_m_per_s
        )
        surface_state_norm = np.zeros_like(encoded_surface, dtype=np.float32)
        surface_state_norm[surface_finite] = encoded_surface[surface_finite]

        with h5py.File(source_processed, "r") as source:
            sim_points = np.asarray(source["volume_xyz_sim_m"], dtype=np.float64)
            rotation = np.asarray(source["sim_to_world_rotation"], dtype=np.float64)
        all_world = np.einsum("nc,dc->nd", sim_points, rotation)
        bounds_min = all_world.min(axis=0)
        bounds_max = all_world.max(axis=0)
        extent = np.maximum(bounds_max - bounds_min, 1.0e-8)
        surface_norm = np.clip(
            (surface_world.astype(np.float64) - bounds_min) / extent, 0.0, 1.0
        ).astype(np.float32)

        # Wind direction/speed and dt scale are per-volume-case constants.
        wind_direction = static_fx[0, 0, 7:10].astype(np.float32)
        speed_norm = float(static_fx[0, 0, 10])
        boundary_dt_scale = float(boundary_feat[0, 0, 7])
        arrays = {
            "query_xyz": query_xyz,
            "vol_state_norm": vol_state_norm,
            "valid_mask": valid_mask,
            "fluid_mask": fluid_mask,
            "static_fx": static_fx,
            "boundary_feat": boundary_feat,
            "surface_world_norm": surface_norm,
            "surface_state_norm": surface_state_norm,
            "surface_finite": surface_finite,
            "surface_normal_world": surface_normal,
            "surface_wall_velocity": surface_wall,
            "wind_direction": wind_direction,
            "speed_norm": speed_norm,
            "boundary_dt_scale": boundary_dt_scale,
        }
        self._payload_put(record.trajectory_id, arrays)
        return arrays
