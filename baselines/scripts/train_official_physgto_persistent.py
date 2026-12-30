#!/usr/bin/env python3
"""Train official PhysGTO on persistent surface+volume graph transitions."""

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
from scipy.spatial import cKDTree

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
from multibaseline.normalization import StateNormalizer  # noqa: E402
from multibaseline.official_backends import build_official_physgto_task2  # noqa: E402
from multibaseline.persistent_graph_dataset import (  # noqa: E402
    PersistentGraphDataset,
    iter_batches,
    resolve_selection_split,
    sample_stream,
)


def make_edges(xyz: np.ndarray, neighbors: int) -> torch.Tensor:
    tree = cKDTree(xyz)
    _, indices = tree.query(xyz, k=neighbors + 1, workers=1)
    source = np.repeat(np.arange(xyz.shape[0]), neighbors)
    target = indices[:, 1:].reshape(-1)
    return torch.from_numpy(np.stack((source, target), axis=-1).astype(np.int64))


_EDGE_CACHE: dict[bytes, torch.Tensor] = {}


def make_edges_cached(xyz: np.ndarray, neighbors: int) -> torch.Tensor:
    """Neighbour graph keyed by the coordinates.

    ``run_sample`` used to rebuild a cKDTree over all 27648 points for *every*
    sample, but the query point set is identical for every frame of a
    trajectory - so the graph is computed once and reused.
    """
    key = np.ascontiguousarray(xyz, dtype=np.float32).tobytes()
    hit = _EDGE_CACHE.get(key)
    if hit is None:
        hit = make_edges(xyz, neighbors)
        _EDGE_CACHE[key] = hit
    return hit


def physgto_condition(sample: dict, device: torch.device) -> torch.Tensor:
    boundary = sample["boundary_feat"]
    point_type = sample["node_type"].unsqueeze(-1)
    condition = torch.cat(
        (
            boundary[:, 0:1],
            sample["target_mask"].to(boundary.dtype).unsqueeze(-1),
            boundary[:, 6:7],
            boundary[:, 2:5],
            point_type,
        ),
        dim=-1,
    )
    return condition.to(device)


def run_sample(model, sample: dict, device: torch.device, neighbors: int):
    xyz = sample["xyz"].numpy()
    edges = make_edges_cached(xyz, neighbors).to(device).unsqueeze(0)
    xyz_t = sample["xyz"].to(device).unsqueeze(0)
    state_in = sample["previous_state"].to(device).unsqueeze(0)
    node_type = physgto_condition(sample, device).unsqueeze(0)
    time_now = torch.tensor([[float(sample["time_index"])]], dtype=torch.float32, device=device)
    prediction, _ = model(xyz_t, edges, time_now, state_in, node_type)
    return prediction[0]


def run_batch(model, samples: list[dict], device: torch.device, neighbors: int):
    """Batched equivalent of ``run_sample``.

    PhysGTO's forward is written for [B, N, C]; the trainer used to feed B=1 one
    sample at a time (316 ms/sample, ~1 TFLOP effective).  Each sample keeps its
    own edge list (cached per coordinate set) so a batch that spans two robots
    stays correct.
    """
    edges = torch.stack(
        [make_edges_cached(s["xyz"].numpy(), neighbors) for s in samples]
    ).to(device)
    node_pos = torch.stack([s["xyz"] for s in samples]).to(device)
    state_in = torch.stack([s["previous_state"] for s in samples]).to(device)
    node_type = torch.stack([physgto_condition(s, device) for s in samples])
    t_all = torch.tensor(
        [[float(s["time_index"])] for s in samples], dtype=torch.float32, device=device
    )
    prediction, _ = model(node_pos, edges, t_all, state_in, node_type)
    return prediction


def run_epoch(
    model,
    dataset: PersistentGraphDataset,
    indices: list[int],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    *,
    batch_size: int,
    neighbors: int,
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
                prediction = run_batch(model, samples, device, neighbors)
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
                    prediction = run_sample(model, sample, device, neighbors)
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
    parser.add_argument("--neighbors", type=int, default=8)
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
    selection_split = resolve_selection_split(args.manifest)
    train_data = PersistentGraphDataset(
        args.manifest,
        "train",
        normalizer,
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    val_data = PersistentGraphDataset(
        args.manifest,
        selection_split,
        normalizer,
        volume_point_limit=args.limit_volume_points,
        surface_point_limit=args.limit_surface_points,
        include_surface=not args.exclude_surface,
    )
    model = build_official_physgto_task2().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-5)
    mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)
    eps_u = float(getattr(normalizer, "eps_u", 1.0e-8))
    eps_p = float(getattr(normalizer, "eps_p", 1.0e-8))
    run_manifest = {
        "model": "physgto_persistent_surface",
        "config": str(args.config.resolve()),
        "data_manifest": str(args.manifest.resolve()),
        "normalizer": str(args.normalizer.resolve()),
        "batch_size": args.batch_size,
        "epoch_semantics": "one_full_pass_over_all_training_transitions",
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "neighbors": args.neighbors,
        "loss_metric": "balanced_relative_l2 (vol+surf)",
        "tf32": fast_math,
        "selection_samples": int(args.selection_samples),
        "selection_split": selection_split,
        "surface_role": "persistent_masked_graph_nodes",
        "surface_method": "excluded_volume_only_control" if args.exclude_surface else "persistent_surface_nodes",
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        sample = train_data[0]
        model.train()
        prediction = run_sample(model, sample, device, args.neighbors)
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
        # The final metrics use the full split.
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
                batch_size=args.batch_size, neighbors=args.neighbors,
                max_samples=args.max_samples, num_workers=args.num_workers,
                batch_forward=args.batch_forward,
                mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
            )
            t_train = time.perf_counter()
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model, val_data, val_indices, device, None,
                    batch_size=args.batch_size, neighbors=args.neighbors,
                    max_samples=args.max_samples, num_workers=args.num_workers,
                    batch_forward=args.batch_forward,
                    mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
                )
            rollout_metrics = maybe_rollout_metrics(
                args,
                model,
                val_data,
                val_indices,
                device,
                lambda m, ss, d: run_batch(m, ss, d, args.neighbors),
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
            json.dumps({"model": "physgto_persistent_surface", "epochs_completed": epoch,
                        "best_epoch": best_epoch, "best_validation_loss": best,
                        "best_rollout_epoch": best_rollout_epoch,
                        "best_validation_rollout_relative_l2": best_rollout,
                        "status": "completed"}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
