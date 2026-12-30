"""Compute persistence diagnostics on one or more RoboCFD-4D splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT / "src")]

from dynasolver.metrics import resolve_scoring, score_frame
from multibaseline.losses import weighted_mse
from multibaseline.normalization import StateNormalizer
from multibaseline.persistent_graph_dataset import PersistentGraphDataset, split_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/persistence.json"))
    parser.add_argument("--horizon", type=int, default=49, help="0 = full trajectory")
    parser.add_argument(
        "--split", choices=("train", "validation", "test", "all"), default="all"
    )
    parser.add_argument("--max-trajs", type=int, default=0)
    parser.add_argument(
        "--protocol", choices=("reported", "common"), default="reported"
    )
    args = parser.parse_args()
    splits = split_counts(args.manifest)
    if args.split != "all" and not splits.get(args.split):
        parser.error(f"No trajectories in split={args.split!r}")
    norm = StateNormalizer.from_json(args.normalizer)
    mean = torch.as_tensor(norm.mean, dtype=torch.float32)
    std = torch.as_tensor(norm.std, dtype=torch.float32)
    scoring = resolve_scoring(args.protocol, baseline=True)
    result = {
        "baseline": "persistence",
        "horizon": args.horizon,
        "splits": {},
        "mse_space": "zscore",
        "metric_space": "nondim",
        **scoring.metadata(),
    }
    for split in splits if args.split == "all" else [args.split]:
        ds = PersistentGraphDataset(args.manifest, split, norm)
        groups = defaultdict(list)
        for index, (record, time) in enumerate(ds.samples):
            groups[record.trajectory_id].append((time, index))
        rows = []
        for tid in sorted(groups)[: args.max_trajs or None]:
            errors, mse = [], []
            for step, (_, index) in enumerate(
                sorted(groups[tid])[: args.horizon or None]
            ):
                sample = ds[index]
                if step == 0:
                    initial = sample["previous_state"]
                target, mask, w = (
                    sample["target_state"],
                    sample["target_mask"],
                    sample["weight"],
                )
                if scoring.fluid_only:
                    mask = mask & sample["target_fluid"]
                mse.append(
                    weighted_mse(
                        initial[None], target[None], mask[None], w[None]
                    ).item()
                )
                errors.append(score_frame(initial, target, mask, w, mean, std, scoring))
            vel, pressure, joint = np.mean(errors, axis=0)
            rows.append(
                {
                    "trajectory_id": tid,
                    "steps": len(errors),
                    "one_step_mse": mse[0],
                    "rollout_mse": float(np.mean(mse)),
                    "rollout_relative_l2": float(joint),
                    "relative_l2_velocity": float(vel),
                    "relative_l2_pressure": float(pressure),
                    "mean_rel_l2": float((vel + pressure) / 2),
                }
            )
        ds.close()
        result["splits"][split] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved persistence diagnostics to {args.output}")


if __name__ == "__main__":
    main()
