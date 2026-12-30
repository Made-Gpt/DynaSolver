#!/usr/bin/env python3
"""Generate a small schema-valid synthetic RoboCFD-4D dataset for end-to-end smoke runs.

Produces:
  <out-dir>/trajectories/*.h5
  <out-dir>/manifest.json
  <out-dir>/normalizer.json
  <out-dir>/toy_config.yaml

Example (CPU end-to-end smoke test in ~20 seconds):
  source scripts/env.sh
  python scripts/make_toy_dataset.py --out-dir /tmp/dynasolver_toy
  python scripts/train_temporal_cfd.py \
    --config /tmp/dynasolver_toy/toy_config.yaml \
    --manifest /tmp/dynasolver_toy/manifest.json \
    --normalizer-path /tmp/dynasolver_toy/normalizer.json \
    --output-dir /tmp/dynasolver_toy/run \
    --device cpu
  python scripts/eval_waterlily20_rollout_vp.py \
    --run-dir /tmp/dynasolver_toy/run \
    --checkpoint checkpoint_best.pt \
    --manifest /tmp/dynasolver_toy/manifest.json \
    --output-dir /tmp/dynasolver_toy/eval \
    --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "dynasolver"
for _p in (REPO_ROOT, PKG_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from data_provider.dynamic_cfd import (  # noqa: E402
    DynamicStateNormalizer,
    load_trajectory_manifest,
    validate_trajectory_hdf5,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_synthetic_trajectory(
    path: Path,
    *,
    frames: int,
    points: int,
    links: int,
    speed_m_per_s: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    # Fixed normalized Eulerian query grid in [-1, 1]^3
    query = rng.uniform(-1.0, 1.0, size=(points, 3)).astype(np.float32)
    points_world = query * 2.0
    times = np.linspace(0.0, 0.05 * (frames - 1), frames, dtype=np.float64)

    # Moving spherical boundary center simulating articulated motion
    phase = np.linspace(0.0, np.pi, frames, dtype=np.float32)
    centers = np.stack(
        [0.25 * np.sin(phase), 0.10 * np.cos(phase), np.zeros_like(phase)], axis=-1
    )
    radius = 0.25
    rel = query[None, :, :] - centers[:, None, :]  # [T, N, 3]
    dist = np.linalg.norm(rel, axis=-1)  # [T, N]
    sdf = (dist - radius).astype(np.float32)

    fluid_bool = sdf >= 0.0
    # Guarantee enough fluid & surface points at every frame
    fluid_bool[:, : max(4, points // 4)] = True
    valid = np.ones((frames, points), dtype=np.uint8)
    fluid = fluid_bool.astype(np.uint8)

    normals = rel / np.maximum(dist[..., None], 1e-6)
    normals = normals.astype(np.float32)

    # Smooth synthetic unsteady flow field [u, v, w, p]
    state = np.empty((frames, points, 4), dtype=np.float32)
    for t in range(frames):
        omega = 0.3 * t
        state[t, :, 0] = speed_m_per_s * (1.0 + 0.1 * np.sin(query[:, 0] + omega))
        state[t, :, 1] = speed_m_per_s * (0.1 * np.cos(query[:, 1] + omega))
        state[t, :, 2] = speed_m_per_s * (0.05 * np.sin(query[:, 2] - omega))
        state[t, :, 3] = (speed_m_per_s**2) * (0.05 * np.cos(query[:, 0] - omega))

    wall_velocity = np.zeros((frames - 1, points, 3), dtype=np.float32)
    dt = max(float(times[1] - times[0]), 1e-6)
    center_vel = (centers[1:] - centers[:-1]) / dt  # [T-1, 3]
    wall_velocity[:] = center_vel[:, None, :]

    boundary = np.empty((frames - 1, points, 8), dtype=np.float32)
    boundary[..., 0] = sdf[:-1]
    boundary[..., 1] = sdf[1:] - sdf[:-1]
    boundary[..., 2:5] = wall_velocity
    boundary[..., 5] = fluid[:-1]
    boundary[..., 6] = fluid[1:]
    boundary[..., 7] = dt

    static_fx = np.empty((frames, points, 11), dtype=np.float32)
    static_fx[..., :3] = query[None, :, :]
    static_fx[..., 3] = sdf
    static_fx[..., 4:7] = normals
    static_fx[..., 7:10] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    static_fx[..., 10] = float(speed_m_per_s) / 8.0

    # Mark near-surface points per frame with slightly higher loss weight
    surface_mask = (np.abs(sdf) < 0.25).astype(np.uint8)
    loss_weight = np.where(surface_mask.any(axis=0), 1.5, 1.0).astype(np.float32)

    transforms = np.broadcast_to(np.eye(4, dtype=np.float32), (frames, links, 4, 4)).copy()
    link_velocity = np.zeros((frames - 1, links, 6), dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["speed_m_per_s"] = float(speed_m_per_s)
        handle.create_dataset("points_world_m", data=points_world)
        handle.create_dataset("query_xyz_normalized", data=query)
        handle.create_dataset("times", data=times)
        handle.create_dataset("state_raw", data=state)
        handle.create_dataset("valid_mask", data=valid)
        handle.create_dataset("fluid_mask", data=fluid)
        handle.create_dataset("surface_mask", data=surface_mask)
        handle.create_dataset("sdf", data=sdf)
        handle.create_dataset("nearest_normal", data=normals)
        handle.create_dataset("wall_velocity", data=wall_velocity)
        handle.create_dataset("boundary_feat", data=boundary)
        handle.create_dataset("static_fx", data=static_fx)
        handle.create_dataset("loss_weight", data=loss_weight)
        handle.create_dataset("link_transform", data=transforms)
        handle.create_dataset("link_velocity", data=link_velocity)


def build_toy_config(
    *,
    manifest_path: Path,
    normalizer_path: Path,
    runs_root: Path,
    points: int,
    frames: int,
    epochs: int,
) -> dict:
    return {
        "schema_version": 1,
        "experiment_id": "dynasolver_toy_smoke",
        "status": "smoke",
        "paths": {
            "code_root": ".",
            "data_root": str(manifest_path.parent),
            "manifest": str(manifest_path),
            "normalizer": str(normalizer_path),
            "runs_root": str(runs_root),
        },
        "model": {
            "name": "TemporalTransolver",
            "space_dim": 3,
            "fun_dim": 11,
            "state_dim": 4,
            "boundary_dim": 8,
            "n_hidden": 32,
            "n_heads": 4,
            "n_layers": 2,
            "slice_num": 8,
            "mlp_ratio": 2,
            "dropout": 0.0,
            "act": "gelu",
            "geotype": "unstructured",
            "window_frames": 4,
            "history_frames": 3,
            "use_short_window": True,
            "use_long_memory": False,
            "use_rope": True,
            "use_temporal_scale_gate": False,
            "use_hist_state_embed": True,
            "use_flash_attn": False,
            "branch_mode": "surface_volume_latent",
            "cross_vs_scale_init": 0.0,
            "share_cross_weights": True,
            "point_decoder_layers": 2,
            "short_scale_init": 0.001,
            "long_scale_init": 0.001,
            "slice_mode": "fast",
        },
        "training": {
            "initialization": "from_scratch",
            "points": points,
            "subset_seed": 20260829,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-5,
            "epochs": epochs,
            "early_stop_patience": 100,
            "early_stop_min_epoch": 0,
            "max_grad_norm": 1.0,
            "seeds": [17],
            "selection_split": "validation",
            "selection_metric": "validation_loss",
            "validation_rollout_steps": frames - 1,
            "validation_rollout_every": 1,
            "validation_rollout_max_trajs": 0,
            "detach_memory_each_step": True,
            "hist_noise_std": 0.0,
            "temporal_bptt_mode": "legacy",
            "sample_stride": 4,
            "shuffle": True,
            "parallel_causal_tf": True,
            "parallel_window_frames": 4,
            "clip_replay": True,
            "replay_prob": 0.5,
            "replay_prob_schedule": [
                {"until_epoch": 1, "prob": 0.0, "mode": "hold"},
                {"until_epoch": 2, "prob": 0.5, "mode": "hold"},
            ],
            "unroll_steps": 1,
            "train_loss_mode": "mse",
            "channel_loss_weights": [1.0, 1.0, 1.0, 2.0],
        },
        "artifacts": {
            "logs_dir": None,
            "run_dir_template": "{stamp}_{initialization}_n{points}",
            "write_history_json": True,
            "write_experiment_index": True,
            "link_train_log": False,
        },
        "description": "Tiny synthetic DynaSolver config for end-to-end smoke testing",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("g1_u4_p0_train0", "g1", "train", 4.0, 101),
        ("g1_u6_p0_train1", "g1", "train", 6.0, 102),
        ("a1_u4_p0_val0", "a1", "validation", 4.0, 201),
        ("h1_2_u6_p0_test0", "h1_2", "test", 6.0, 301),
    ]
    records = []
    for tid, robot, split, speed, seed in specs:
        h5_path = traj_dir / f"{tid}.h5"
        write_synthetic_trajectory(
            h5_path,
            frames=args.frames,
            points=args.points,
            links=2,
            speed_m_per_s=speed,
            seed=seed,
        )
        validate_trajectory_hdf5(h5_path, expected_state_dim=4)
        records.append(
            {
                "trajectory_id": tid,
                "robot": robot,
                "split": split,
                "hdf5_path": f"trajectories/{h5_path.name}",
                "training_data_eligible": True,
                "point_bank_id": f"toy_bank_n{args.points}",
                "speed_m_per_s": speed,
                "sha256": _sha256(h5_path),
            }
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "trajectories": records}, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = load_trajectory_manifest(
        manifest_path,
        require_all_splits=True,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=True,
    )
    normalizer = DynamicStateNormalizer.fit_from_manifest(
        manifest,
        u_ref_m_per_s=1.0,
        l_ref_m=1.0,
    )
    normalizer_path = out_dir / "normalizer.json"
    normalizer_path.write_text(
        json.dumps(normalizer.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    cfg = build_toy_config(
        manifest_path=manifest_path,
        normalizer_path=normalizer_path,
        runs_root=out_dir / "runs",
        points=args.points,
        frames=args.frames,
        epochs=args.epochs,
    )
    cfg_path = out_dir / "toy_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print(f"Wrote synthetic dataset to {out_dir}")
    print(f"  manifest:   {manifest_path}")
    print(f"  normalizer: {normalizer_path}")
    print(f"  config:     {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
