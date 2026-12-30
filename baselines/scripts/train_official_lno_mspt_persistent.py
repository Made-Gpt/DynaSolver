#!/usr/bin/env python3
"""Train LinearNO / MSPT on persistent surface+volume nodes.

The persistent surface rows are stuffed into the same node list as the
volume cells.  Each node feature is previous_state(4) + static_fx(11) +
boundary_feat(8) + node_type(1) = 24 channels.  MSPT additionally receives the
dynamic node coordinates; LinearNO receives coordinates through static_fx and
the fixed node ordering.
"""

from __future__ import annotations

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

from multibaseline.losses import balanced_relative_l2, weighted_mse  # noqa: E402
from multibaseline.perf import enable_fast_math, selection_indices  # noqa: E402
from multibaseline.rollout import (  # noqa: E402
    ROLLOUT_CSV_FIELDS,
    maybe_rollout_metrics,
    rollout_csv_row,
)
from multibaseline.new_baselines import (  # noqa: E402
    LinearNOTransitionAdapter,
    MSPTTransitionAdapter,
    build_linearno,
    build_mspt,
)
from multibaseline.normalization import StateNormalizer  # noqa: E402
from multibaseline.persistent_graph_dataset import (  # noqa: E402
    PersistentGraphDataset,
    iter_batches,
    resolve_selection_split,
    sample_stream,
)

FEATURE_DIM = 4 + 11 + 8 + 1  # previous + static + boundary + node type


def build_model(name: str):
    if name == "linearno":
        return LinearNOTransitionAdapter(build_linearno(input_dim=FEATURE_DIM), input_dim=FEATURE_DIM)
    if name == "mspt":
        return MSPTTransitionAdapter(
            build_mspt(input_dim=FEATURE_DIM), feature_dim=FEATURE_DIM
        )
    raise ValueError(name)


def run_sample(model, sample: dict, device: torch.device, name: str):
    features = torch.cat(
        (
            sample["previous_state"],
            sample["static_fx"],
            sample["boundary_feat"],
            sample["node_type"].unsqueeze(-1),
        ),
        dim=-1,
    ).to(device).unsqueeze(0)
    if name == "linearno":
        return model(features)[0]
    else:
        prediction = model(sample["xyz"].to(device).unsqueeze(0), features)[0]
        return prediction


def run_batch(model, samples: list[dict], device: torch.device, name: str):
    """Return one prediction per sample with shape [B, N, 4]."""
    features = torch.stack(
        [
            torch.cat(
                (
                    s["previous_state"],
                    s["static_fx"],
                    s["boundary_feat"],
                    s["node_type"].unsqueeze(-1),
                ),
                dim=-1,
            )
            for s in samples
        ]
    ).to(device)
    if name == "linearno":
        return model(features)
    xyz = torch.stack([s["xyz"] for s in samples]).to(device)
    return model(xyz, features)


def run_epoch(
    model,
    dataset: PersistentGraphDataset,
    indices: list[int],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    *,
    name: str,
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
                prediction = run_batch(model, samples, device, name)
                volume_target = torch.stack([s["volume_target"] for s in samples]).to(device)
                volume_mask = torch.stack([s["volume_mask"] for s in samples]).to(device)
                surface_target = torch.stack([s["surface_target"] for s in samples]).to(device)
                surface_mask = torch.stack([s["surface_mask"] for s in samples]).to(device)
                weight = torch.stack([s["weight"] for s in samples]).to(device)
                if mean is not None and std is not None:
                    loss = balanced_relative_l2(
                        prediction, volume_target, volume_mask, weight, mean, std, eps_u=eps_u, eps_p=eps_p
                    ).mean() + balanced_relative_l2(
                        prediction, surface_target, surface_mask, weight, mean, std, eps_u=eps_u, eps_p=eps_p
                    ).mean()
                else:
                    loss = weighted_mse(prediction, volume_target, volume_mask, weight)
                if training:
                    loss.backward()
                total += float(loss.detach()) * len(samples)
                count += len(samples)
            else:
                for sample in samples:
                    prediction = run_sample(model, sample, device, name)
                    volume_target = sample["volume_target"].to(device)
                    volume_mask = sample["volume_mask"].to(device)
                    surface_target = sample["surface_target"].to(device)
                    surface_mask = sample["surface_mask"].to(device)
                    weight = sample["weight"].to(device)
                    if mean is not None and std is not None:
                        loss = balanced_relative_l2(
                            prediction.unsqueeze(0), volume_target.unsqueeze(0), volume_mask.unsqueeze(0),
                            weight.unsqueeze(0), mean, std, eps_u=eps_u, eps_p=eps_p,
                        ).mean() + balanced_relative_l2(
                            prediction.unsqueeze(0), surface_target.unsqueeze(0), surface_mask.unsqueeze(0),
                            weight.unsqueeze(0), mean, std, eps_u=eps_u, eps_p=eps_p,
                        ).mean()
                    else:
                        loss = weighted_mse(
                            prediction.unsqueeze(0), volume_target.unsqueeze(0),
                            volume_mask.unsqueeze(0), weight.unsqueeze(0)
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
    parser.add_argument("--model", choices=("linearno", "mspt"), required=True)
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "robocfd4d_base.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--limit-volume-points", type=int)
    parser.add_argument("--limit-surface-points", type=int)
    parser.add_argument("--exclude-surface", action="store_true")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="TF32 matmuls on A100/A800 (default on)")
    parser.add_argument("--selection-samples", type=int, default=0,
                        help="per-epoch checkpoint selection uses this many validation samples (0 = all)")
    parser.add_argument("--resume", action="store_true",
                        help="resume model/optimizer/epoch from <output-dir>/checkpoint_last.pt")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="also save checkpoints/epoch_XXX.pt every N epochs (0 = off)")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    fast_math = enable_fast_math(bool(args.tf32))
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normalizer = StateNormalizer.from_json(args.normalizer)
    mean = torch.as_tensor(normalizer.mean, dtype=torch.float32)
    std = torch.as_tensor(normalizer.std, dtype=torch.float32)
    eps_u = float(getattr(normalizer, "eps_u", 1.0e-8))
    eps_p = float(getattr(normalizer, "eps_p", 1.0e-8))
    selection_split = resolve_selection_split(args.manifest)
    train_data = PersistentGraphDataset(
        args.manifest, "train", normalizer,
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    val_data = PersistentGraphDataset(
        args.manifest, selection_split, normalizer,
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-5)
    run_manifest = {
        "model": f"{args.model}_persistent_surface",
        "config": str(args.config.resolve()),
        "data_manifest": str(args.manifest.resolve()),
        "normalizer": str(args.normalizer.resolve()),
        "feature_channels": FEATURE_DIM,
        "batch_size": args.batch_size,
        "epoch_semantics": "one_full_pass_over_all_training_transitions",
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "loss_metric": "weighted_mse",
        "tf32": fast_math,
        "selection_samples": int(args.selection_samples),
        "selection_split": selection_split,
        "surface_method": "excluded_volume_only_control" if args.exclude_surface else "direct_stuff_persistent_surface_nodes",
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        sample = train_data[0]
        model.train()
        prediction = run_sample(model, sample, device, args.model)
        target = sample["target_state"].to(device)
        mask = sample["target_mask"].to(device)
        weight = sample["weight"].to(device)
        loss = weighted_mse(
            prediction.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0), weight.unsqueeze(0)
        )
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
    start_epoch = 1
    best = float("inf")
    best_epoch = 0
    best_rollout = float("inf")
    best_rollout_epoch = 0
    best_rollout_overall = float("inf")
    last_ckpt_path = args.output_dir / "checkpoint_last.pt"
    if bool(getattr(args, "resume", False)) and last_ckpt_path.exists():
        resume_ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(resume_ckpt["model"])
        if resume_ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best = float(resume_ckpt.get("validation_loss", best))
        best_epoch = int(resume_ckpt.get("epoch", 0))
        best_rollout_path = args.output_dir / "checkpoint_best_rollout.pt"
        if best_rollout_path.exists():
            br = torch.load(best_rollout_path, map_location="cpu", weights_only=True)
            best_rollout = float(
                br.get("validation_rollout_balanced", br.get("validation_rollout_relative_l2", best_rollout))
            )
            best_rollout_epoch = int(br.get("epoch", 0))
        print(f"[resume] {last_ckpt_path} epoch={start_epoch - 1} -> continue at {start_epoch}", flush=True)
    history_mode = (
        "a"
        if (
            bool(getattr(args, "resume", False))
            and history_path.exists()
            and history_path.stat().st_size > 0
        )
        else "w"
    )
    if history_mode == "a":
        with history_path.open(newline="", encoding="utf-8") as _reader:
            existing_header = next(csv.reader(_reader), None) or []
        if "validation_rollout_velocity" not in existing_header:
            history_path.replace(history_path.with_name("epoch_history.prev.csv"))
            history_mode = "w"
    with history_path.open(history_mode, newline="", encoding="utf-8") as stream:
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
        if history_mode == "w":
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
                name=args.model, batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                batch_forward=args.batch_forward,
                mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
            )
            t_train = time.perf_counter()
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model, val_data, val_indices, device, None,
                    name=args.model, batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                    batch_forward=args.batch_forward,
                    mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
                )
            rollout_metrics = maybe_rollout_metrics(
                args,
                model,
                val_data,
                val_indices,
                device,
                lambda m, ss, d: run_batch(m, ss, d, args.model),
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
            checkpoint_every = int(getattr(args, "checkpoint_every", 0) or 0)
            if checkpoint_every > 0 and epoch % checkpoint_every == 0:
                ckpt_dir = args.output_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": validation_metrics["loss"]},
                           ckpt_dir / f"epoch_{epoch:03d}.pt")
            if validation_metrics["loss"] < best:
                best = validation_metrics["loss"]
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": best},
                           args.output_dir / "checkpoint_best.pt")
            rollout_score = rollout_metrics.get("balanced_mean")
            if rollout_score is None:
                rollout_score = rollout_metrics.get("relative_l2_mean")
            if rollout_score is not None and rollout_score < best_rollout:
                best_rollout = rollout_score
                best_rollout_epoch = epoch
                best_rollout_overall = rollout_metrics.get("relative_l2_mean", best_rollout_overall)
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": validation_metrics["loss"],
                            "validation_rollout_balanced": best_rollout,
                            "validation_rollout_relative_l2": rollout_metrics.get("relative_l2_mean")},
                           args.output_dir / "checkpoint_best_rollout.pt")
            if epoch - best_epoch >= args.patience:
                break
        (args.output_dir / "summary.json").write_text(
            json.dumps({"model": run_manifest["model"], "epochs_completed": epoch,
                        "best_epoch": best_epoch, "best_validation_loss": best,
                        "best_rollout_epoch": best_rollout_epoch,
                        "best_validation_rollout_balanced": best_rollout,
                        "best_validation_rollout_relative_l2": best_rollout_overall,
                        "status": "completed"}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
