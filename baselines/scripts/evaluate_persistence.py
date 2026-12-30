from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from multibaseline.contract import inspect_manifest
from multibaseline.data import load_transition
from multibaseline.metrics import weighted_masked_mse, weighted_relative_l2
from multibaseline.normalization import StateNormalizer


def trajectory_rollout(trajectory, normalizer, horizon: int) -> tuple[float, float]:
    with h5py.File(trajectory.hdf5_path, "r") as handle:
        initial_raw = np.asarray(handle["state_raw"][0], dtype=np.float32)
        initial_mask = (
            np.asarray(handle["valid_mask"][0], dtype=bool)
            & np.asarray(handle["fluid_mask"][0], dtype=bool)
        )
        current_state = np.zeros((trajectory.points, trajectory.state_dim), dtype=np.float32)
        current_state[initial_mask] = normalizer.encode(initial_raw[initial_mask])
        predictions = []
        targets = []
        masks = []
        weights = []
        for time_index in range(min(horizon, trajectory.frames - 1)):
            target_raw = np.asarray(handle["state_raw"][time_index + 1], dtype=np.float32)
            valid = np.asarray(handle["valid_mask"][time_index + 1], dtype=bool)
            fluid = np.asarray(handle["fluid_mask"][time_index + 1], dtype=bool)
            mask = valid & fluid
            target_encoded = np.zeros_like(current_state)
            current_valid = np.asarray(handle["valid_mask"][time_index], dtype=bool)
            current_fluid = np.asarray(handle["fluid_mask"][time_index], dtype=bool)
            current_mask = current_valid & current_fluid
            # Match the production persistence rollout: once a point is
            # inactive, its state remains zero instead of being reintroduced.
            current_state = current_state * current_mask[:, None]
            previous_encoded = current_state.copy()
            target_encoded[mask] = normalizer.encode(target_raw[mask])
            predictions.append(previous_encoded)
            targets.append(target_encoded)
            masks.append(mask)
            weights.append(np.where(mask, np.asarray(handle["loss_weight"]), 0.0))
        mse = [weighted_masked_mse(p, t, m, w) for p, t, m, w in zip(predictions, targets, masks, weights)]
        rel = [weighted_relative_l2(p, t, m, w) for p, t, m, w in zip(predictions, targets, masks, weights)]
    return float(np.mean(mse)), float(np.mean(rel))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True, help="Path to trajectory manifest JSON")
    parser.add_argument("--normalizer", type=Path, required=True, help="Path to normalizer JSON")
    parser.add_argument("--output", type=Path, default=Path("outputs/persistence_g1_16wind.json"))
    parser.add_argument("--horizon", type=int, default=199)
    args = parser.parse_args()
    normalizer = StateNormalizer.from_json(args.normalizer)
    trajectories = inspect_manifest(args.manifest)
    result = {"baseline": "persistence", "horizon": args.horizon, "splits": {}}
    for split in ("train", "validation", "test"):
        rows = []
        for trajectory in trajectories:
            if trajectory.split != split:
                continue
            transition = load_transition(trajectory, 0, normalizer)
            one_step = weighted_masked_mse(
                transition.previous_state,
                transition.target_state,
                transition.loss_mask,
                transition.loss_weight,
            )
            rollout_mse, rollout_relative_l2 = trajectory_rollout(trajectory, normalizer, args.horizon)
            rows.append({"trajectory_id": trajectory.trajectory_id, "one_step_mse": one_step, "rollout_mse": rollout_mse, "rollout_relative_l2": rollout_relative_l2})
        result["splits"][split] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
