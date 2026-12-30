#!/usr/bin/env python3
"""Evaluate a RoboCFD-4D baseline on a split using an explicit rollout metric."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dynasolver.metrics import PROTOCOLS, PROTOCOL_HELP, resolve_scoring, score_frame  # noqa: E402


def _resolve_baseline_root(cli: str | None) -> Path:
    raw = cli or os.environ.get("DYNASOLVER_BASELINE_ROOT")
    if raw:
        root = Path(os.path.expandvars(raw)).expanduser().resolve()
    else:
        root = (REPO_ROOT / "baselines").resolve()
    if not (root / "scripts" / "evaluate_baselines.py").is_file():
        raise SystemExit(
            f"missing evaluate_baselines.py under {root}. "
            "Use the bundled baselines/ directory or pass --baseline-root / DYNASOLVER_BASELINE_ROOT."
        )
    return root


def _load_eval_mod(baseline_root: Path):
    path = baseline_root / "scripts" / "evaluate_baselines.py"
    spec = importlib.util.spec_from_file_location("robocfd_evaluation", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _import_multibaseline(baseline_root: Path):
    """Import external multibaseline package after putting its src on sys.path."""
    for p in (
        baseline_root / "src",
        baseline_root / "scripts",
    ):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from multibaseline.normalization import StateNormalizer
    from multibaseline.persistent_graph_dataset import PersistentGraphDataset

    return StateNormalizer, PersistentGraphDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--normalizer", type=Path, required=True)
    p.add_argument("--checkpoint", default="checkpoint_best_rollout.pt")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--baseline-root",
        type=str,
        default=None,
        help="External baseline workspace (or set DYNASOLVER_BASELINE_ROOT).",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-test-trajs", type=int, default=0, help="0 = all")
    p.add_argument("--split", default="test", choices=("train", "validation", "test"))
    p.add_argument("--metric-space", default="nondim", choices=("nondim", "zscore", "standardized"))
    p.add_argument("--horizon", "--max-steps", dest="horizon", type=int, default=0, help="0 = full traj")
    p.add_argument("--protocol", choices=PROTOCOLS, default="reported", help=PROTOCOL_HELP)
    p.add_argument("--decimals", type=int, default=6)
    p.add_argument("--neighbors", type=int, default=16)
    p.add_argument("--bsms-hierarchy", type=Path, help="Optional precomputed BSMS topology.")
    p.add_argument(
        "--robots",
        type=str,
        default="",
        help="comma-separated robot prefixes to keep (e.g. h1_2,h1,solo,a1). "
        "Empty = all test trajs. Match is on trajectory_id (h1_2 before h1).",
    )
    p.add_argument(
        "--traj-ids",
        type=str,
        default="",
        help="comma-separated trajectory_ids to keep (exact match). Empty = all.",
    )
    p.add_argument(
        "--save-fields",
        action="store_true",
        help="dump per-traj NPZ under output-dir/fields/ (pred/gt [T,N,4], xyz, masks)",
    )
    args = p.parse_args()
    if min(args.horizon, args.max_test_trajs) < 0:
        p.error("--max-steps and --max-test-trajs must be nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable. Use --device cpu.")
    return args


def _robot_of(tid: str) -> str:
    return tid.rsplit("_u", 1)[0]


@torch.no_grad()
def rollout_vp_baseline(
    model,
    dataset,
    run_sample,
    device: torch.device,
    *,
    max_trajs: int = 0,
    horizon: int = 0,
    robots: set[str] | None = None,
    traj_ids_keep: set[str] | None = None,
    normalizer=None,
    metric_space: str = "nondim",
    protocol: str = "reported",
    save_fields: bool = False,
    fields_dir: Path | None = None,
) -> dict[str, Any]:
    from multibaseline.rollout import _seed_history, _stack_history, resolve_history_frames, rollout_target

    scoring = resolve_scoring(protocol, baseline=True)
    history_frames = resolve_history_frames(model, dataset)
    groups: dict[str, list[tuple[int, int]]] = {}
    for index, (record, time_index) in enumerate(dataset.samples):
        groups.setdefault(record.trajectory_id, []).append((int(time_index), index))

    traj_ids = sorted(groups)
    if robots:
        traj_ids = [tid for tid in traj_ids if _robot_of(tid) in robots]
        print(f"robot filter={sorted(robots)} → {len(traj_ids)} trajs", flush=True)
    if traj_ids_keep:
        traj_ids = [tid for tid in traj_ids if tid in traj_ids_keep]
        print(f"traj-ids filter={sorted(traj_ids_keep)} → {len(traj_ids)} trajs", flush=True)
        missing = traj_ids_keep - set(traj_ids)
        if missing:
            raise ValueError(f"Trajectories outside the selected split or filters: {sorted(missing)}")
    if not traj_ids:
        raise ValueError("No trajectories match the selected split and filters")
    if max_trajs > 0:
        traj_ids = traj_ids[:max_trajs]

    per_traj: list[dict[str, Any]] = []
    vel_curves: list[list[float]] = []
    p_curves: list[list[float]] = []
    all_curves: list[list[float]] = []

    if metric_space == "nondim":
        if normalizer is None:
            raise ValueError("nondim metrics require a normalizer")
        mean_t = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
        std_t = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)
    else:
        mean_t = torch.zeros(4, device=device)
        std_t = torch.ones(4, device=device)
    if model is not None:
        model.eval()
    for ti, tid in enumerate(traj_ids):
        items = sorted(groups[tid])
        if horizon > 0:
            items = items[:horizon]
        print(f"  AR {ti+1}/{len(traj_ids)} {tid} steps={len(items)}", flush=True)
        window: list[torch.Tensor] = []
        all_list: list[float] = []
        vel_list: list[float] = []
        p_list: list[float] = []
        # Build [T=n_steps+1, N, 4]: frame 0 = GT seed; frames 1.. = AR preds.
        pred_frames: list[np.ndarray] = []
        gt_frames: list[np.ndarray] = []
        query_xyz = None
        valid_frames: list[np.ndarray] = []
        fluid_frames: list[np.ndarray] = []
        for step, (_time_index, sample_index) in enumerate(items):
            sample = dataset[sample_index]
            if step == 0:
                window = _seed_history(sample["previous_state"])
                if save_fields:
                    prev0 = sample["previous_state"]
                    if prev0.ndim == 3:
                        prev0 = prev0[-1]
                    seed = prev0.detach().cpu().numpy().astype(np.float32)
                    pred_frames.append(seed.copy())
                    gt_frames.append(seed.copy())
                    query_xyz = sample["xyz"].detach().cpu().numpy().astype(np.float32)
                    valid_frames.append(sample["previous_valid"].numpy())
                    fluid_frames.append(sample["previous_fluid"].numpy())
            else:
                sample = dict(sample)
                stacked = _stack_history(window, history_frames)
                sample["previous_state"] = stacked if stacked is not None else window[-1]
            prediction = run_sample(model, sample)
            if isinstance(prediction, tuple):
                prediction = prediction[0]
            if prediction.ndim == 3:
                prediction = prediction[0]
            target, mask = rollout_target(sample, "selection" if scoring.merged_targets else "benchmark")
            if scoring.fluid_only:
                mask = mask & sample["target_fluid"]
            target = target.to(device)
            mask = mask.to(device)
            weight = sample["weight"].to(device)
            pred = prediction if prediction.device == device else prediction.to(device)
            velocity, pressure, overall = score_frame(pred, target, mask, weight, mean_t, std_t, scoring)
            all_list.append(overall)
            vel_list.append(velocity)
            p_list.append(pressure)
            window.append(pred.detach().cpu())
            if len(window) > history_frames:
                del window[0]
            if save_fields:
                pred_frames.append(pred.detach().cpu().numpy().astype(np.float32))
                gt_frames.append(target.detach().cpu().numpy().astype(np.float32))
                valid_frames.append(mask.detach().cpu().numpy().astype(np.bool_))
                fluid_frames.append(sample["target_fluid"].numpy())
        vel_curves.append(vel_list)
        p_curves.append(p_list)
        all_curves.append(all_list)
        traj_entry: dict[str, Any] = {
            "trajectory_id": tid,
            "robot": _robot_of(tid),
            "steps": len(all_list),
            "relative_l2_all_mean": float(np.mean(all_list)),
            "relative_l2_velocity_mean": float(np.mean(vel_list)),
            "relative_l2_pressure_mean": float(np.mean(p_list)),
            "per_step_relative_l2_velocity": vel_list,
            "per_step_relative_l2_pressure": p_list,
            "per_step_relative_l2_all": all_list,
        }
        if save_fields and fields_dir is not None and pred_frames:
            safe_id = str(tid).replace("/", "_")
            npz_path = fields_dir / f"{safe_id}.npz"
            pred_state = np.stack(pred_frames, axis=0)
            gt_state = np.stack(gt_frames, axis=0)
            valid = np.stack(valid_frames, axis=0)
            np.savez_compressed(
                npz_path,
                pred_state=pred_state,
                gt_state=gt_state,
                query_xyz=query_xyz,
                valid=valid,
                fluid=np.stack(fluid_frames, axis=0),
                base_weight=sample["weight"].detach().cpu().numpy().astype(np.float32),
                keyframe_timeline=np.asarray([items[0][0]] + [t + 1 for t, _ in items], dtype=np.int32),
                per_step_relative_l2_all=np.asarray(all_list, dtype=np.float64),
                per_step_relative_l2_velocity=np.asarray(vel_list, dtype=np.float64),
                per_step_relative_l2_pressure=np.asarray(p_list, dtype=np.float64),
                relative_l2_all_mean=np.float64(traj_entry["relative_l2_all_mean"]),
                relative_l2_velocity_mean=np.float64(
                    traj_entry["relative_l2_velocity_mean"]
                ),
                relative_l2_pressure_mean=np.float64(
                    traj_entry["relative_l2_pressure_mean"]
                ),
            )
            traj_entry["fields_npz"] = str(npz_path)
        per_traj.append(traj_entry)
    return {
        "per_traj": per_traj,
        "vel_curves": vel_curves,
        "p_curves": p_curves,
        "all_curves": all_curves,
    }


def _mean_pad(curves: list[list[float]]) -> list[float]:
    if not curves:
        return []
    n = max(len(c) for c in curves)
    out = []
    for i in range(n):
        vals = [c[i] for c in curves if i < len(c)]
        out.append(float(np.mean(vals)) if vals else float("nan"))
    return out


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_root = _resolve_baseline_root(args.baseline_root)
    StateNormalizer, PersistentGraphDataset = _import_multibaseline(baseline_root)

    eval_mod = _load_eval_mod(baseline_root)
    import re

    # strip version suffix for arm key (gino_v2 -> gino), match eval_finished_arms.sh
    arm_key = re.sub(r"_(v[0-9]+|legacy[0-9]*)$", "", args.arm)

    if arm_key not in eval_mod.ARMS:
        raise SystemExit(f"Unknown baseline: {arm_key}")
    if arm_key == "persistence" and args.protocol == "selection":
        raise SystemExit("Persistence has no checkpoint selection. Use reported or common.")
    scoring = resolve_scoring(args.protocol, baseline=True)
    print(f"scoring={scoring.metadata()}", flush=True)
    normalizer = StateNormalizer.from_json(args.normalizer)
    if arm_key != "persistence" and args.run_dir is None:
        raise SystemExit("--run-dir is required unless --arm persistence")
    history_frames = 5 if arm_key == "gns" else 1
    if args.run_dir is not None:
        run_manifest_path = args.run_dir / "run_manifest.json"
        if run_manifest_path.is_file():
            history_frames = max(
                int(json.loads(run_manifest_path.read_text()).get("history_frames", history_frames) or history_frames),
                1,
            )
    traj_ids_keep: set[str] | None = None
    if str(args.traj_ids).strip():
        traj_ids_keep = {x.strip() for x in str(args.traj_ids).split(",") if x.strip()}

    ds = PersistentGraphDataset(
        args.manifest, args.split, normalizer, drop_boundary=True, state_history=history_frames
    )

    if not len(ds):
        raise SystemExit(f"No transitions in split={args.split!r}")
    model, run_sample, model_meta = eval_mod.build(
        arm_key,
        args.run_dir,
        args.manifest,
        device,
        args.neighbors,
        args.checkpoint,
        bsms_hierarchy=args.bsms_hierarchy,
    )
    print(
        f"arm={args.arm} key={arm_key} ckpt={args.checkpoint} "
        f"ep={model_meta.get('checkpoint_epoch')} hist={history_frames}",
        flush=True,
    )

    robots: set[str] | None = None
    if str(args.robots).strip():
        robots = {x.strip() for x in str(args.robots).split(",") if x.strip()}
    fields_dir: Path | None = None
    if args.save_fields:
        fields_dir = out_dir / "fields"
        fields_dir.mkdir(parents=True, exist_ok=True)
        print(f"save_fields -> {fields_dir}", flush=True)

    rolled = rollout_vp_baseline(
        model,
        ds,
        run_sample,
        device,
        max_trajs=args.max_test_trajs,
        horizon=args.horizon,
        robots=robots,
        traj_ids_keep=traj_ids_keep,
        normalizer=normalizer,
        metric_space=args.metric_space,
        protocol=args.protocol,
        save_fields=bool(args.save_fields),
        fields_dir=fields_dir,
    )
    per_traj = rolled["per_traj"]
    vel_mean_per_frame = _mean_pad(rolled["vel_curves"])
    p_mean_per_frame = _mean_pad(rolled["p_curves"])
    all_mean_per_frame = _mean_pad(rolled["all_curves"])

    summary = {
        "label": args.arm,
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "split": args.split,
        **scoring.metadata(),
        "metric_space": args.metric_space,
        "manifest": str(args.manifest),
        "checkpoint": args.checkpoint if args.run_dir else None,
        "checkpoint_meta": model_meta,
        "n_trajs": len(per_traj),
        "n_steps": len(vel_mean_per_frame),
        "robots": sorted(robots) if robots else None,
        "save_fields": bool(args.save_fields),
        "fields_dir": str(fields_dir) if fields_dir is not None else None,
        "average": {
            "relative_l2_all": float(np.mean([t["relative_l2_all_mean"] for t in per_traj])),
            "relative_l2_velocity": float(
                np.mean([t["relative_l2_velocity_mean"] for t in per_traj])
            ),
            "relative_l2_pressure": float(
                np.mean([t["relative_l2_pressure_mean"] for t in per_traj])
            ),
            "mean_rel_l2": float(np.mean([
                (t["relative_l2_velocity_mean"] + t["relative_l2_pressure_mean"]) / 2
                for t in per_traj
            ])),
        },
        "per_frame": {
            "relative_l2_all": all_mean_per_frame,
            "relative_l2_velocity": vel_mean_per_frame,
            "relative_l2_pressure": p_mean_per_frame,
        },
        "trajectories": per_traj,
    }
    dest = out_dir / "rollout_vp.json"
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if fields_dir is not None:
        index_path = fields_dir / "index.json"
        index_path.write_text(
            json.dumps(
                {
                    "label": summary["label"],
                    "n_trajs": summary["n_trajs"],
                    "robots": summary["robots"],
                    "average": summary["average"],
                    "trajectories": [
                        {
                            "trajectory_id": t["trajectory_id"],
                            "robot": t.get("robot"),
                            "fields_npz": t.get("fields_npz"),
                            "relative_l2_all_mean": t["relative_l2_all_mean"],
                            "relative_l2_velocity_mean": t["relative_l2_velocity_mean"],
                            "relative_l2_pressure_mean": t["relative_l2_pressure_mean"],
                        }
                        for t in per_traj
                    ],
                    "note": (
                        "pred_state/gt_state normalizer space [T,N,4]; "
                        "T=n_steps+1 with frame0=GT seed, frames1..=AR preds."
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {index_path}", flush=True)

    nd = int(args.decimals)
    avg = summary["average"]
    print("\n=== average ===", flush=True)
    print(f"relative_l2_all      = {avg['relative_l2_all']:.{nd}f}", flush=True)
    print(f"relative_l2_velocity = {avg['relative_l2_velocity']:.{nd}f}", flush=True)
    print(f"relative_l2_pressure = {avg['relative_l2_pressure']:.{nd}f}", flush=True)
    print(f"mean_rel_l2          = {avg['mean_rel_l2']:.{nd}f}", flush=True)
    print(f"wrote {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
