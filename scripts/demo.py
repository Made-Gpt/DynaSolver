#!/usr/bin/env python3
"""Run a single-trajectory DynaSolver rollout demo on a real RoboCFD-4D Base test case.

Downloads one test trajectory (a1_u4_yaw_m20) and the pretrained DynaSolver
checkpoint from ModelScope (reusing local cache on later runs), then runs 1-step
(default) or multi-step autoregressive rollout in nondimensional space.

Examples:
    python scripts/demo.py --device cpu
    python scripts/demo.py --device cuda --steps 49
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "dynasolver")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dynasolver.checkpoint import load_temporal_model, load_trajectory_arrays
from dynasolver.eval import rollout_vp

DEFAULT_CASE_REL = "processed/52_18_34/base/datasets/a1/a1_u4_yaw_m20_g52x18x34.h5"
DEFAULT_SPEED = 4.0
DEFAULT_ENDPOINT = "https://www.modelscope.ai"


def _ensure_assets(cache_dir: Path, endpoint: str) -> tuple[Path, Path]:
    os.environ.setdefault("MODELSCOPE_ENDPOINT", endpoint)


    ckpt_dir = cache_dir / "checkpoints" / "dynasolver"
    if not (ckpt_dir / "checkpoint_best_rollout.pt").is_file():
        print("Downloading pretrained DynaSolver checkpoint...")
        from modelscope.hub.snapshot_download import snapshot_download
        snapshot_download(
            model_id="Made-QianRui/Dynasolver_Baselines",
            local_dir=str(cache_dir / "checkpoints"),
            allow_patterns=["dynasolver/*"],
        )

    h5_path = cache_dir / "RoboCFD-4D" / DEFAULT_CASE_REL
    if not h5_path.is_file():
        print("Downloading RoboCFD-4D test trajectory (a1_u4_yaw_m20)...")
        from modelscope.hub.snapshot_download import snapshot_download
        snapshot_download(
            repo_id="Made-QianRui/RoboCFD-4D",
            repo_type="dataset",
            local_dir=str(cache_dir / "RoboCFD-4D"),
            allow_patterns=[DEFAULT_CASE_REL],
        )
    return ckpt_dir, h5_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="Rollout steps to predict (1..49, default: 1).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo_a1"))
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt_dir, h5_path = _ensure_assets(args.cache_dir, args.endpoint)
    model, cfg, normalizer, manifest = load_temporal_model(
        ckpt_dir, device, checkpoint="checkpoint_best_rollout.pt"
    )
    n_points = int(manifest.get("points", 31824))
    traj = load_trajectory_arrays(
        h5_path,
        point_indices=np.arange(n_points, dtype=np.int64),
        normalizer=normalizer,
        speed=DEFAULT_SPEED,
    )
    tr_meta = manifest.get("training", {})
    history_frames = int(tr_meta.get("history_frames", cfg["model"].get("history_frames", 3)))
    parallel_causal_tf = bool(tr_meta.get("parallel_causal_tf", True))
    norm_mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
    norm_std = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)

    res = rollout_vp(
        model,
        traj,
        history_frames=history_frames,
        device=device,
        max_steps=int(args.steps),
        keyframe_timeline=None,
        parallel_causal_tf=parallel_causal_tf,
        metric_space="nondim",
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    vel_pct = res["relative_l2_velocity_mean"] * 100.0
    pre_pct = res["relative_l2_pressure_mean"] * 100.0
    mean_pct = 0.5 * (vel_pct + pre_pct)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "case": "a1_u4_yaw_m20",
        "steps": res["steps"],
        "metric_space": "nondim",
        "avg_vel_rel_l2_pct": round(vel_pct, 2),
        "avg_pre_rel_l2_pct": round(pre_pct, 2),
        "mean_rel_l2_pct": round(mean_pct, 2),
        "per_step_vel_pct": [round(x * 100.0, 4) for x in res["per_step_relative_l2_velocity"]],
        "per_step_pre_pct": [round(x * 100.0, 4) for x in res["per_step_relative_l2_pressure"]],
    }
    out_json = args.output_dir / f"metrics_{res['steps']}steps.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Case: a1_u4_yaw_m20 ({res['steps']} step(s), nondim)")
    print(f"  Velocity Rel-L2 : {vel_pct:.2f}%")
    print(f"  Pressure Rel-L2 : {pre_pct:.2f}%")
    print(f"  Mean L2         : {mean_pct:.2f}%")
    print(f"Saved metrics to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
