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

from multibaseline.losses import qianrui_weighted_mse  # noqa: E402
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
        return model(features)
    else:
        prediction = model(sample["xyz"].to(device).unsqueeze(0), features)[0]
        return prediction


def model_supports_batch(model) -> bool:
    """LinearNO now batches too: the vendored forward accepts [B, N, C] and its
    attention never mixes points across batch elements (see the patch note in
    vendor/linearno/.../LinearAttnNeuralOperator.py)."""
    return True


def run_batch(model, samples: list[dict], device: torch.device, name: str):
    """Batched equivalent of ``run_sample``: one forward for the whole group.

    Same features, same loss - just [B, N, C] instead of B forwards at batch=1.
    Models that cannot batch (vendor LinearNO) fall back to per-sample forwards
    and the outputs are stacked, so the caller sees an identical [B, N, 4].
    """
    if not model_supports_batch(model):
        return torch.stack([run_sample(model, s, device, name) for s in samples])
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
) -> dict[str, float]:
    training = optimizer is not None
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
                target = torch.stack([s["target_state"] for s in samples]).to(device)
                mask = torch.stack([s["target_mask"] for s in samples]).to(device)
                weight = torch.stack([s["weight"] for s in samples]).to(device)
                loss = qianrui_weighted_mse(prediction, target, mask, weight)
                if training:
                    loss.backward()
                total += float(loss.detach()) * len(samples)
                count += len(samples)
            else:
                for sample in samples:
                    prediction = run_sample(model, sample, device, name)
                    target = sample["target_state"].to(device)
                    mask = sample["target_mask"].to(device)
                    weight = sample["weight"].to(device)
                    loss = qianrui_weighted_mse(
                        prediction.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0), weight.unsqueeze(0)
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
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-forward", action=argparse.BooleanOptionalAction, default=True,
                        help="stack the whole group into one [B,N,C] forward (default on)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="prefetch workers for per-sample preparation (0 = inline)")
    parser.add_argument("--validation-rollout-steps", type=int, default=0)
    parser.add_argument("--validation-rollout-max-trajs", type=int, default=0)
    parser.add_argument("--validation-rollout-batch-size", type=int, default=0)
    parser.add_argument("--config", type=Path, default=Path("configs/gh1_vol32x16x16_surface_persistent_lno_mspt.yaml"))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--limit-volume-points", type=int)
    parser.add_argument("--limit-surface-points", type=int)
    parser.add_argument("--exclude-surface", action="store_true")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="TF32 matmuls on A100/A800 (default on)")
    parser.add_argument("--selection-samples", type=int, default=512,
                        help="per-epoch checkpoint selection uses this many test samples (0 = all)")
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
    # Final setting has no validation split -> select the best checkpoint on test.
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
        "loss_metric": "qianrui_weighted_mse",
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
        loss = qianrui_weighted_mse(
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
    with history_path.open("w", newline="", encoding="utf-8") as stream:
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
        writer.writeheader()
        train_indices = list(range(len(train_data)))
        # Per-epoch selection only needs enough test samples to rank epochs;
        # the final metrics still use the full split (see --selection-samples).
        val_indices = selection_indices(
            val_data.samples, list(range(len(val_data))),
            int(args.selection_samples), seed=args.seed,
        )
        best = float("inf")
        best_epoch = 0
        best_rollout = float("inf")
        best_rollout_epoch = 0
        for epoch in range(1, args.epochs + 1):
            t_epoch = time.perf_counter()
            train_metrics = run_epoch(
                model, train_data, train_indices, device, optimizer,
                name=args.model, batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                batch_forward=args.batch_forward,
            )
            t_train = time.perf_counter()
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model, val_data, val_indices, device, None,
                    name=args.model, batch_size=args.batch_size, max_samples=args.max_samples, num_workers=args.num_workers,
                    batch_forward=args.batch_forward,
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
            json.dumps({"model": run_manifest["model"], "epochs_completed": epoch,
                        "best_epoch": best_epoch, "best_validation_loss": best,
                        "best_rollout_epoch": best_rollout_epoch,
                        "best_validation_rollout_relative_l2": best_rollout,
                        "status": "completed"}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
