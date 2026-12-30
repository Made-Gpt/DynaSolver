#!/usr/bin/env python3
"""Construct the released baseline models and evaluate one-step predictions."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from multibaseline.normalization import StateNormalizer  # noqa: E402
from multibaseline.persistent_graph_dataset import PersistentGraphDataset  # noqa: E402

CHANNELS = ("u", "v", "w", "p")


def load_module(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ARMS = {
    "linearno": ("train_official_lno_mspt_persistent.py", "lno_mspt"),
    "mspt": ("train_official_lno_mspt_persistent.py", "lno_mspt"),
    "galerkin_transformer": ("train_surface_point_persistent.py", "surface_point"),
    "bsms": ("train_surface_point_persistent.py", "surface_point"),
    "gino": ("train_official_query_volumeonly.py", "query"),
    "gaot": ("train_official_query_volumeonly.py", "query"),
    "abupt": ("train_official_query_volumeonly.py", "query"),
    "transolver": ("train_official_query_volumeonly.py", "query"),
    "fno": ("train_official_query_volumeonly.py", "query"),
    "unet": ("train_official_query_volumeonly.py", "query"),
    "gnot": ("train_official_query_volumeonly.py", "query"),
    "p3d": ("train_official_query_volumeonly.py", "query"),
    "mwt": ("train_official_query_volumeonly.py", "query"),
    "uno": ("train_official_query_volumeonly.py", "query"),
    "cno": ("train_official_query_volumeonly.py", "query"),
    "graphvit": ("train_official_query_volumeonly.py", "query"),
    "dilresnet": ("train_official_query_volumeonly.py", "query"),
    "gat": ("train_official_query_volumeonly.py", "query"),
    "dpot": ("train_official_query_volumeonly.py", "query"),
    "deeponet": ("train_official_query_volumeonly.py", "query"),
    "mgn": ("train_dynamic_graph_persistent.py", "dynamic_graph"),
    "gns": ("train_dynamic_graph_persistent.py", "dynamic_graph"),
    "physgto": ("train_official_physgto_persistent.py", "physgto"),
    "persistence": ("", "persistence"),
}


def build(
    arm: str,
    run_dir: Path,
    manifest: Path,
    device: torch.device,
    neighbors: int,
    checkpoint: str = "checkpoint_best_rollout.pt",
    bsms_hierarchy: Path | None = None,
    deeponet_output_norm: bool = False,
):
    filename, kind = ARMS[arm]
    if kind == "persistence":
        call = lambda m, s: s["previous_state"].to(device)  # noqa: E731
        return None, call, {"persistence": True}
    mod = load_module(filename)
    if kind == "lno_mspt":
        model, run_sample = mod.build_model(arm), mod.run_sample
        call = lambda m, s: run_sample(m, s, device, arm)  # noqa: E731
        meta: dict = {}
    elif kind == "surface_point":
        # ``bsms`` needs the same hierarchy file the trainer used (the second
        # argument is ignored by deeponet / gk_transformer).
        model = mod.build_model(
            arm, bsms_hierarchy, manifest=manifest, deeponet_output_norm=deeponet_output_norm
        )
        call = lambda m, s: mod.run_sample(m, s, device)  # noqa: E731
        meta = {}
    elif kind == "dynamic_graph":
        # The radius-graph builder requires an explicit history length; read it
        # from the run manifest so GNS (5 frames) and MGN (1 frame) both work.
        graph_history = 5 if arm == "gns" else 1
        manifest_path = Path(run_dir) / "run_manifest.json"
        if manifest_path.is_file():
            graph_history = max(
                int(
                    json.loads(manifest_path.read_text(encoding="utf-8")).get(
                        "history_frames", graph_history
                    )
                    or graph_history
                ),
                1,
            )
        ns = SimpleNamespace(
            variant=arm, manifest=manifest, limit_volume_points=None, k=16,
            target_degree=16, max_degree=64, latent_size=128,
            mlp_hidden_size=128, mlp_num_hidden_layers=2, message_passing_steps=15,
            history=graph_history,
        )
        model = mod.build_graph_model(ns)
        call = lambda m, s: mod.run_sample(m, s, device)  # noqa: E731
        meta = {}
    elif kind == "query":
        # Check the current and legacy feature widths (16 and 9 channels)
        # against the complete state dict before selecting an adapter.
        # Always unpickle onto CPU: some ckpts store CUDA tensors and
        # map_location=cuda fails when the loader process has not yet
        # initialised the CUDA context (or when CUDA_VISIBLE_DEVICES
        # differs from the save device). Model is moved with .to(device) below.
        ckpt = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True)
        state = dict(ckpt["model"])
        # neuralop FNO.state_dict() injects a non-tensor "_metadata" key that
        # nn.Module.load_state_dict rejects; weights_only conversions drop it,
        # but still strip here so the full training ckpt also loads.
        state.pop("_metadata", None)
        widths = (mod.QUERY_FEATURE_DIM, mod.LEGACY_QUERY_FEATURE_DIM)
        model = None
        last_error: Exception | None = None
        for width in widths:
            candidate = mod.build_model(arm, int(width))
            try:
                candidate.load_state_dict(state)
            except RuntimeError as exc:  # size mismatch -> try the other width
                last_error = exc
                continue
            model = candidate
            meta = {"query_feature_dim": int(width)}
            break
        if model is None:
            raise RuntimeError(
                f"{arm}: checkpoint matches none of the feature widths {widths}: {last_error}"
            )
        call = lambda m, s: mod.run_sample(  # noqa: E731
            m, arm, s, device, meta["query_feature_dim"]
        )
        model.to(device).eval()
        # the model may consume fewer channels than the feature vector carries
        # (DeepONet state-only ablation); record what it actually reads
        meta["model_input_channels"] = int(
            getattr(model, "input_channels", meta["query_feature_dim"])
        )
        meta["checkpoint_epoch"] = int(ckpt.get("epoch", -1))
        meta["checkpoint_file"] = checkpoint
        return model, call, meta
    else:
        model = mod.build_official_physgto_task2()
        call = lambda m, s: mod.run_sample(m, s, device, neighbors)  # noqa: E731
        meta = {"neighbors": neighbors}
    if checkpoint is None:
        # diagnostics can ask for a freshly initialised model
        meta["checkpoint_epoch"] = -1
        meta["checkpoint_file"] = None
        meta["untrained"] = True
        return model.to(device).eval(), call, meta
    ckpt = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True)
    state = dict(ckpt["model"])
    state.pop("_metadata", None)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    meta["checkpoint_epoch"] = int(ckpt.get("epoch", -1))
    meta["checkpoint_file"] = checkpoint
    return model, call, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--normalizer", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--neighbors", type=int, default=16)
    ap.add_argument(
        "--checkpoint",
        default="checkpoint_best_rollout.pt",
        help=(
            "checkpoint file inside --run-dir; use checkpoint_best_rollout.pt for "
            "the rollout-best weights (default: checkpoint_best_rollout.pt)"
        ),
    )
    ap.add_argument("--split", choices=("train", "validation", "test"), default="test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument(
        "--bsms-hierarchy",
        type=Path,
        default=None,
        help="hierarchy file for the bsms arm (must match the one used in training)",
    )
    ap.add_argument(
        "--rollout-steps",
        type=int,
        default=0,
        help="0 = skip; >0 runs the autoregressive rollout over this many transitions",
    )
    ap.add_argument(
        "--rollout-max-trajs",
        type=int,
        default=8,
        help="0 = every trajectory in the split",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.arm != "persistence" and args.run_dir is None:
        raise SystemExit("--run-dir is required for trained arms")
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    rec_by_id = {t["trajectory_id"]: t for t in payload["trajectories"]}
    train_robots = {t["robot"] for t in rec_by_id.values() if t["split"] == "train"}
    train_conditions = {(t["robot"], t["case_id"]) for t in rec_by_id.values() if t["split"] == "train"}

    normalizer = StateNormalizer.from_json(args.normalizer)
    # Multi-frame arms such as GNS must be fed the same
    # warmup window at eval time as during training, otherwise the model tiles a
    # single frame into a frozen history and every metric silently changes.
    history_frames = 5 if args.arm == "gns" else 1
    if args.run_dir is not None:
        run_manifest_path = Path(args.run_dir) / "run_manifest.json"
        if run_manifest_path.is_file():
            history_frames = max(
                int(json.loads(run_manifest_path.read_text(encoding="utf-8")).get("history_frames", history_frames) or history_frames),
                1,
            )
    ds = PersistentGraphDataset(
        args.manifest,
        args.split,
        normalizer,
        drop_boundary=True,
        state_history=history_frames,
    )
    if not len(ds):
        raise SystemExit(f"No transitions in split={args.split!r}")
    model, run_sample, model_meta = build(
        args.arm,
        args.run_dir,
        args.manifest,
        device,
        args.neighbors,
        args.checkpoint,
        args.bsms_hierarchy,
    )

    # accumulators keyed by (scope, group)
    acc: dict[tuple[str, str], dict[str, np.ndarray | float]] = {}

    def slot(scope: str, group: str) -> dict[str, np.ndarray | float]:
        key = (scope, group)
        if key not in acc:
            acc[key] = {
                "n": 0.0,
                "se": np.zeros(4, dtype=np.float64),
                "t2": np.zeros(4, dtype=np.float64),
                "w_mse": 0.0,
                "w_sum": 0.0,
            }
        return acc[key]

    order = list(range(len(ds)))
    if args.max_samples is not None:
        order = order[: args.max_samples]

    with torch.no_grad():
        for i in order:
            sample = ds[i]
            pred = run_sample(model, sample)
            if isinstance(pred, tuple):
                pred = pred[0]
            pred = pred[0] if pred.ndim == 3 else pred
            target = sample["target_state"].to(device)
            mask = sample["target_mask"].to(device)
            weight = sample["weight"].to(device)
            surf = sample["surface_mask"].to(device)
            err2 = (pred - target).pow(2)
            traj = rec_by_id[sample["trajectory_id"]]
            if traj["robot"] not in train_robots:
                group = "cross_robot"
            elif (traj["robot"], traj["case_id"]) not in train_conditions:
                group = "wind_holdout"
            else:
                group = "seen_condition"
            for scope, sel in (("all", mask), ("volume", mask & ~surf), ("surface", mask & surf)):
                w = (weight * sel.to(weight.dtype))
                denom = float(w.sum())
                if denom <= 0:
                    continue
                point_mse = err2.mean(dim=-1)
                for g in ("all", group):
                    s = slot(scope, g)
                    s["n"] += 1.0
                    s["w_mse"] += float((point_mse * w).sum() / denom)
                    s["w_sum"] += 1.0
                    we = (w.unsqueeze(-1) * err2).sum(dim=0).cpu().numpy()
                    wt = (w.unsqueeze(-1) * target.pow(2)).sum(dim=0).cpu().numpy()
                    s["se"] += we
                    s["t2"] += wt

    result: dict[str, dict] = {}
    for (scope, group), s in sorted(acc.items()):
        if s["n"] <= 0:
            continue
        se = s["se"]
        t2 = s["t2"]
        rel = np.sqrt(se / np.maximum(t2, 1e-30))
        result[f"{scope}|{group}"] = {
            "samples": int(s["n"]),
            "weighted_mse": s["w_mse"] / s["w_sum"],
            "relative_l2": float(np.sqrt(se.sum() / max(t2.sum(), 1e-30))),
            **{f"rel_l2_{c}": float(rel[i]) for i, c in enumerate(CHANNELS)},
        }

    out = {
        "arm": args.arm,
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "split": args.split,
        "metric_space": "zscore",
        "manifest": str(args.manifest),
        "device": str(device),
        "drop_boundary": True,
        "state_history_frames": history_frames,
        "checkpoint": model_meta,
        "metrics": result,
    }
    if args.rollout_steps:
        from baselines.scripts.eval_rollout import rollout_vp_baseline

        rollout = rollout_vp_baseline(
            model, ds, run_sample, device, normalizer=normalizer,
            max_trajs=args.rollout_max_trajs, horizon=args.rollout_steps,
        )
        rows = rollout["per_traj"]
        out["rollout"] = {
            "metric_space": "nondim",
            "protocol": "reported",
            "n_trajs": len(rows),
            "mean_rel_l2": float(np.mean([
                (row["relative_l2_velocity_mean"] + row["relative_l2_pressure_mean"]) / 2
                for row in rows
            ])),
            "trajectories": rows,
        }
    dest = args.out or ((args.run_dir or Path(".")) / f"eval_{args.split}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
