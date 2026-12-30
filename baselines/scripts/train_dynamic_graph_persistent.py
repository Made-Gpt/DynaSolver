#!/usr/bin/env python3
"""Train dynamic-graph MGN-kNN / SDF-GNS on persistent surface+volume data."""

from __future__ import annotations

import os

# Keep the per-process thread footprint minimal: on this shared, oversubscribed
# box a default OpenMP pool fails with "libgomp: Thread creation failed:
# Resource temporarily unavailable".  Must run before torch is imported.
for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from multibaseline.dynamic_graph_surrogates import DynamicGraphSurrogate  # noqa: E402
from multibaseline.losses import balanced_relative_l2, weighted_mse  # noqa: E402
from multibaseline.perf import enable_fast_math, selection_indices  # noqa: E402
from multibaseline.rollout import (  # noqa: E402
    ROLLOUT_CSV_FIELDS,
    maybe_rollout_metrics,
    rollout_csv_row,
)
from multibaseline.normalization import StateNormalizer  # noqa: E402
from multibaseline.persistent_graph_dataset import (  # noqa: E402
    PersistentGraphDataset,
    iter_batches,
    resolve_selection_split,
    sample_stream,
)

DYNASOLVER_PKG = Path(__file__).resolve().parents[2] / "dynasolver"


def build_graph_model(args):
    """Return either our lightweight kNN surrogate or the radius MGN/GNS model."""
    if args.variant not in ("mgn", "gns"):
        return DynamicGraphSurrogate(variant=args.variant, k=args.k)
    if str(DYNASOLVER_PKG) not in sys.path:
        sys.path.insert(0, str(DYNASOLVER_PKG))
    from multibaseline.radius_mgn_gns import build_radius_graph_model  # noqa: E402

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = payload["trajectories"][0]
    import h5py  # noqa: E402

    from multibaseline.contract import resolve_hdf5_path

    with h5py.File(resolve_hdf5_path(args.manifest, entry["hdf5_path"]), "r") as handle:
        points = np.asarray(handle["points_world_m"], dtype=np.float32)
    if args.limit_volume_points is not None:
        points = points[: int(args.limit_volume_points)]
    return build_radius_graph_model(
        points,
        model=args.variant,
        state_dim=4,
        target_degree=int(args.target_degree),
        max_degree=int(args.max_degree),
        latent_size=int(args.latent_size),
        mlp_hidden_size=int(args.mlp_hidden_size),
        mlp_num_hidden_layers=int(args.mlp_num_hidden_layers),
        num_message_passing_steps=int(args.message_passing_steps),
        history=int(args.history),
    )


def run_sample(model, sample: dict, device: torch.device):
    if getattr(model, "model_name", None) in ("mgn", "gns"):
        return model(
            query_xyz=sample["xyz"].to(device).unsqueeze(0),
            static_fx=sample["static_fx"].to(device).unsqueeze(0),
            previous_state=sample["previous_state"].to(device).unsqueeze(0),
            boundary_feat=sample["boundary_feat"].to(device).unsqueeze(0),
        )[0]
    return model(
        xyz=sample["xyz"].to(device),
        previous_state=sample["previous_state"].to(device),
        static_fx=sample["static_fx"].to(device),
        boundary_feat=sample["boundary_feat"].to(device),
        node_type=sample["node_type"].to(device),
    )


def model_supports_batch(model) -> bool:
    return getattr(model, "model_name", None) in ("mgn", "gns")


def run_batch(model, samples: list[dict], device: torch.device):
    """Batched equivalent of ``run_sample`` for the radius-graph models.

    The radius graph is static (built once from the point bank), so the whole
    group can go through in one [B, N, C] pass.  Our own kNN surrogates take a
    per-sample node_type, so they fall back to stacking per-sample outputs.
    """
    if not model_supports_batch(model):
        return torch.stack([run_sample(model, s, device) for s in samples])
    return model(
        query_xyz=torch.stack([s["xyz"] for s in samples]).to(device),
        static_fx=torch.stack([s["static_fx"] for s in samples]).to(device),
        previous_state=torch.stack([s["previous_state"] for s in samples]).to(device),
        boundary_feat=torch.stack([s["boundary_feat"] for s in samples]).to(device),
    )


def run_epoch(
    model,
    dataset: PersistentGraphDataset,
    indices: list[int],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    *,
    batch_size: int,
    max_samples: int | None = None,
    num_workers: int = 0,
    batch_forward: bool = True,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    eps_u: float = 1.0e-8,
    eps_p: float = 1.0e-8,
) -> dict[str, float]:
    training = optimizer is not None
    if mean is not None:
        mean = mean.to(device)
        std = std.to(device)

    def _loss(prediction, target, mask, weight, samples=None):
        if mean is not None and std is not None and samples is not None:
            vol_t = torch.stack([s["volume_target"] for s in samples]).to(device)
            vol_m = torch.stack([s["volume_mask"] for s in samples]).to(device)
            sur_t = torch.stack([s["surface_target"] for s in samples]).to(device)
            sur_m = torch.stack([s["surface_mask"] for s in samples]).to(device)
            return balanced_relative_l2(
                prediction, vol_t, vol_m, weight, mean, std, eps_u=eps_u, eps_p=eps_p
            ).mean() + balanced_relative_l2(
                prediction, sur_t, sur_m, weight, mean, std, eps_u=eps_u, eps_p=eps_p
            ).mean()
        return weighted_mse(prediction, target, mask, weight)
    model.train(training)
    if training:
        random.shuffle(indices)
    if max_samples is not None:
        indices = indices[:max_samples]
    total = 0.0
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        stream = sample_stream(dataset, indices, num_workers=num_workers)
        for samples in iter_batches(stream, batch_size):
            if training:
                optimizer.zero_grad(set_to_none=True)
            if batch_forward:
                prediction = run_batch(model, samples, device)
                target = torch.stack([s["target_state"] for s in samples]).to(device)
                mask = torch.stack([s["target_mask"] for s in samples]).to(device)
                weight = torch.stack([s["weight"] for s in samples]).to(device)
                loss = _loss(prediction, target, mask, weight, samples)
                if training:
                    loss.backward()
                total += float(loss.detach()) * len(samples)
                count += len(samples)
            else:
                for sample in samples:
                    prediction = run_sample(model, sample, device)
                    target = sample["target_state"].to(device)
                    mask = sample["target_mask"].to(device)
                    weight = sample["weight"].to(device)
                    loss = _loss(
                        prediction.unsqueeze(0), target.unsqueeze(0),
                        mask.unsqueeze(0), weight.unsqueeze(0), [sample],
                    )
                    if training:
                        (loss / len(samples)).backward()
                    total += float(loss.detach())
                    count += 1
            if training:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
    return {"loss": total / max(count, 1), "samples": count}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=("mgn_knn", "sdf_gns", "mgn", "gns"), required=True
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-forward", action=argparse.BooleanOptionalAction, default=True,
                        help="stack the whole group into one [B,N,C] forward (default on)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="prefetch workers for per-sample preparation (0 = inline)")
    parser.add_argument("--validation-rollout-steps", type=int, default=49)
    parser.add_argument("--validation-rollout-max-trajs", type=int, default=0)
    parser.add_argument("--validation-rollout-batch-size", type=int, default=0)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--target-degree", type=int, default=16)
    parser.add_argument("--max-degree", type=int, default=64)
    parser.add_argument("--latent-size", type=int, default=128)
    parser.add_argument("--mlp-hidden-size", type=int, default=128)
    parser.add_argument("--mlp-num-hidden-layers", type=int, default=2)
    parser.add_argument("--message-passing-steps", type=int, default=15)
    parser.add_argument("--history", type=int, default=0,
                        help="state frames: 0 = model default (mgn 1, gns 5)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "robocfd4d_base.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from <output-dir>/checkpoint_last.pt (model + optimizer + epoch)",
    )
    parser.add_argument(
        "--lr", type=float, default=1.0e-4, help="AdamW learning rate"
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--limit-volume-points", type=int)
    parser.add_argument("--limit-surface-points", type=int)
    parser.add_argument("--exclude-surface", action="store_true")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="TF32 matmuls on A100/A800 (default on)")
    parser.add_argument("--selection-samples", type=int, default=0,
                        help="per-epoch checkpoint selection uses this many validation samples (0 = all)")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    fast_math = enable_fast_math(bool(args.tf32))
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if int(args.history) <= 0:
        # paper-faithful: MeshGraphNet 1 frame, GNS 5 frames
        args.history = 1 if args.variant == "mgn" else 5
    normalizer = StateNormalizer.from_json(args.normalizer)
    selection_split = resolve_selection_split(args.manifest)
    train_data = PersistentGraphDataset(
        args.manifest, "train", normalizer,
        state_history=int(args.history),
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    val_data = PersistentGraphDataset(
        args.manifest, selection_split, normalizer,
        state_history=int(args.history),
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    model = build_graph_model(args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=1.0e-5
    )
    mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)
    eps_u = float(getattr(normalizer, "eps_u", 1.0e-8))
    eps_p = float(getattr(normalizer, "eps_p", 1.0e-8))
    run_manifest = {
        "model": f"{args.variant}_persistent_surface",
        "history_frames": int(args.history),
        "batch_forward": bool(args.batch_forward),
        "drop_boundary": True,
        "config": str(args.config.resolve()),
        "data_manifest": str(args.manifest.resolve()),
        "normalizer": str(args.normalizer.resolve()),
        "batch_size": args.batch_size,
        "epoch_semantics": "one_full_pass_over_all_training_transitions",
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "k": args.k,
        "target_degree": args.target_degree,
        "max_degree": args.max_degree,
        "latent_size": args.latent_size,
        "mlp_hidden_size": args.mlp_hidden_size,
        "mlp_num_hidden_layers": args.mlp_num_hidden_layers,
        "message_passing_steps": args.message_passing_steps,
        "loss_metric": "balanced_relative_l2 (vol+surf)",
        "tf32": fast_math,
        "selection_samples": int(args.selection_samples),
        "selection_split": selection_split,
        "surface_role": "persistent_masked_graph_nodes",
        "dynamic_edges": True,
        "surface_method": "excluded_volume_only_control" if args.exclude_surface else "direct_stuff_surface_nodes",
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        sample = train_data[0]
        model.train()
        prediction = run_sample(model, sample, device)
        target = sample["target_state"].to(device)
        mask = sample["target_mask"].to(device)
        weight = sample["weight"].to(device)
        pred_b = prediction.unsqueeze(0)
        loss = balanced_relative_l2(
            pred_b, sample["volume_target"].unsqueeze(0).to(device),
            sample["volume_mask"].unsqueeze(0).to(device), weight.unsqueeze(0),
            mean, std, eps_u=eps_u, eps_p=eps_p,
        ).mean() + balanced_relative_l2(
            pred_b, sample["surface_target"].unsqueeze(0).to(device),
            sample["surface_mask"].unsqueeze(0).to(device), weight.unsqueeze(0),
            mean, std, eps_u=eps_u, eps_p=eps_p,
        ).mean()
        loss.backward()
        result = {
            "status": "passed",
            "prediction_shape": list(prediction.shape),
            "target_shape": list(target.shape),
            "active_nodes": int(mask.sum()),
            "surface_nodes": int(sample["surface_count"]),
            "loss": float(loss.detach().cpu()),
            "loss_finite": bool(torch.isfinite(loss)),
            "prediction_finite": bool(torch.isfinite(prediction).all()),
        }
        (args.output_dir / "preflight.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return

    history_path = args.output_dir / "epoch_history.csv"
    # ---- optional resume -------------------------------------------------
    # A trainer can die at an epoch boundary when the DataLoader cannot fork on
    # this shared box; checkpoints already carry model+optimizer+epoch.
    start_epoch = 1
    best = float("inf")
    best_epoch = 0
    best_rollout = float("inf")
    best_rollout_epoch = 0
    resume_path = args.output_dir / "checkpoint_last.pt"
    if args.resume and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as exc:
                print(f"[resume] optimizer state not restored: {exc}", flush=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if history_path.is_file():
            with history_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    try:
                        epoch_value = int(float(row["epoch"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    try:
                        value = float(row["validation_loss"])
                    except (KeyError, TypeError, ValueError):
                        value = float("nan")
                    if value == value and value < best:
                        best, best_epoch = value, epoch_value
                    try:
                        roll = float(row.get("validation_rollout_relative_l2", "nan"))
                    except (TypeError, ValueError):
                        roll = float("nan")
                    if roll == roll and roll < best_rollout:
                        best_rollout, best_rollout_epoch = roll, epoch_value
        print(
            f"[resume] from {resume_path}: last epoch {start_epoch - 1}, "
            f"best_val={best:.4f}@{best_epoch}, best_roll={best_rollout:.4f}@{best_rollout_epoch}",
            flush=True,
        )
    if start_epoch > args.epochs:
        print(f"[resume] nothing to do: {start_epoch - 1} >= {args.epochs} epochs", flush=True)
        epoch = start_epoch - 1
    # A crashed writer can leave a zero-byte CSV (killed before the header was
    # flushed); appending to that would produce a headerless file, so rewrite the
    # header whenever the file is missing or empty.
    need_header = (not history_path.is_file()) or history_path.stat().st_size == 0
    if start_epoch == 1 and history_path.is_file() and not need_header:
        # A fresh (non-resume) start must never destroy an existing curve: keep it
        # beside the new file instead of truncating it.
        history_path.replace(history_path.with_name("epoch_history.prev.csv"))
        need_header = True
    with history_path.open(
        "a" if (start_epoch > 1 and not need_header) else "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "epoch",
                "train_loss",
                "validation_loss",
                *ROLLOUT_CSV_FIELDS,
                "train_seconds",
                "val_seconds",
                "epoch_seconds",
                "gpu_peak_MiB",
                "gpu_reserved_MiB",
                "samples",
            ),
        )
        if start_epoch == 1 or need_header:
            writer.writeheader()
        train_indices = list(range(len(train_data)))
        # Per-epoch selection only needs enough test samples to rank epochs;
        # The final metrics use the full split.
        val_indices = selection_indices(
            val_data.samples, list(range(len(val_data))),
            int(args.selection_samples), seed=args.seed,
        )
        for epoch in range(start_epoch, args.epochs + 1):
            t_epoch = time.perf_counter()
            train_metrics = run_epoch(
                model, train_data, train_indices, device, optimizer,
                batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                batch_forward=args.batch_forward,
                mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
            )
            t_train = time.perf_counter()
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model, val_data, val_indices, device, None,
                    batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                    batch_forward=args.batch_forward,
                    mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
                )
            rollout_metrics = maybe_rollout_metrics(
                args, model, val_data, val_indices, device,
                lambda m, ss, d: run_batch(m, ss, d),
                num_workers=args.num_workers,
            )
            t_val = time.perf_counter()
            if device.type == "cuda":
                gpu_peak = torch.cuda.max_memory_allocated(device) / 2 ** 20
                gpu_reserved = torch.cuda.max_memory_reserved(device) / 2 ** 20
                torch.cuda.reset_peak_memory_stats(device)
            else:
                gpu_peak = gpu_reserved = 0.0
            writer.writerow({"epoch": epoch, "train_loss": train_metrics["loss"],
                             "validation_loss": validation_metrics["loss"],
                             **rollout_csv_row(rollout_metrics),
                             "train_seconds": round(t_train - t_epoch, 2),
                             "val_seconds": round(t_val - t_train, 2),
                             "epoch_seconds": round(t_val - t_epoch, 2),
                             "gpu_peak_MiB": round(gpu_peak, 1),
                             "gpu_reserved_MiB": round(gpu_reserved, 1),
                             "samples": train_metrics.get("samples", 0)})
            stream.flush()
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "validation_loss": validation_metrics["loss"]},
                       args.output_dir / "checkpoint_last.pt")
            if validation_metrics["loss"] < best:
                best = validation_metrics["loss"]
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": best},
                           args.output_dir / "checkpoint_best.pt")
            rollout_mean = rollout_metrics.get("relative_l2_mean")
            if rollout_mean is not None and rollout_mean < best_rollout:
                best_rollout = rollout_mean
                best_rollout_epoch = epoch
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": validation_metrics["loss"],
                            "validation_rollout_relative_l2": best_rollout},
                           args.output_dir / "checkpoint_best_rollout.pt")
            if epoch - best_epoch >= args.patience:
                break
        (args.output_dir / "summary.json").write_text(
            json.dumps({"model": f"{args.variant}_persistent_surface",
                        "epochs_completed": epoch, "best_epoch": best_epoch,
                        "best_validation_loss": best,
                        "best_rollout_epoch": best_rollout_epoch,
                        "best_validation_rollout_relative_l2": best_rollout,
                        "status": "completed"},
                       indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
