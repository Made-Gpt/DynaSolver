from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .losses import balanced_relative_l2, relative_l2_breakdown_torch
from .metrics import weighted_masked_mse, weighted_relative_l2


TENSOR_KEYS = (
    "query_xyz",
    "static_fx",
    "previous_state",
    "boundary_feat",
    "target_state",
    "loss_mask",
    "volume_target",
    "volume_mask",
    "surface_target",
    "surface_mask",
    "loss_weight",
)


def _device_batch(batch: dict, device: torch.device) -> dict:
    return {key: (value.to(device, non_blocking=True) if key in TENSOR_KEYS else value) for key, value in batch.items()}


def _slice_batch(batch: dict, start: int, stop: int) -> dict:
    return {key: (value[start:stop] if key in TENSOR_KEYS else value) for key, value in batch.items()}


def _tensor_from_array(value: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(value, copy=True))


def torch_weighted_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    point_mse = torch.mean(torch.square(prediction - target), dim=-1)
    active_weight = weight * mask.to(weight.dtype)
    return torch.mean(torch.sum(point_mse * active_weight, dim=1) / active_weight.sum(dim=1).clamp_min(1.0e-12))


def torch_weighted_relative_l2(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    active_weight = (weight * mask.to(weight.dtype)).unsqueeze(-1)
    numerator = torch.sum(active_weight * torch.square(prediction - target), dim=(1, 2))
    denominator = torch.sum(active_weight * torch.square(target), dim=(1, 2)).clamp_min(1.0e-12)
    return torch.sqrt(numerator / denominator)


def one_step_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps_u: float = 1.0e-8,
    eps_p: float = 1.0e-8,
    max_batches: int | None = None,
    microbatch_size: int | None = None,
    progress_path: Path | None = None,
    phase: str | None = None,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_persistence = 0.0
    total_data_s = 0.0
    total_compute_ms = 0.0
    samples = 0
    use_cuda = device.type == "cuda"
    context = torch.enable_grad() if train else torch.no_grad()
    iterator = iter(loader)
    batch_index = 0
    with context:
        while True:
            batch_index += 1
            if max_batches is not None and batch_index > max_batches:
                break
            data_start = time.perf_counter()
            try:
                raw = next(iterator)
            except StopIteration:
                break
            total_data_s += time.perf_counter() - data_start
            start_event = torch.cuda.Event(enable_timing=True) if use_cuda else None
            end_event = torch.cuda.Event(enable_timing=True) if use_cuda else None
            if use_cuda:
                start_event.record()
            batch = _device_batch(raw, device)
            batch_size = int(batch["previous_state"].shape[0])
            current_microbatch = microbatch_size or batch_size
            if train:
                optimizer.zero_grad(set_to_none=True)
            for start in range(0, batch_size, current_microbatch):
                stop = min(start + current_microbatch, batch_size)
                microbatch = _slice_batch(batch, start, stop)
                prediction = model(
                    microbatch["query_xyz"],
                    microbatch["static_fx"],
                    microbatch["previous_state"],
                    microbatch["boundary_feat"],
                )
                loss = balanced_relative_l2(
                    prediction,
                    microbatch["volume_target"],
                    microbatch["volume_mask"],
                    microbatch["loss_weight"],
                    mean,
                    std,
                    eps_u=eps_u,
                    eps_p=eps_p,
                ).mean() + balanced_relative_l2(
                    prediction,
                    microbatch["surface_target"],
                    microbatch["surface_mask"],
                    microbatch["loss_weight"],
                    mean,
                    std,
                    eps_u=eps_u,
                    eps_p=eps_p,
                ).mean()
                persistence = balanced_relative_l2(
                    microbatch["previous_state"],
                    microbatch["volume_target"],
                    microbatch["volume_mask"],
                    microbatch["loss_weight"],
                    mean,
                    std,
                    eps_u=eps_u,
                    eps_p=eps_p,
                ).mean() + balanced_relative_l2(
                    microbatch["previous_state"],
                    microbatch["surface_target"],
                    microbatch["surface_mask"],
                    microbatch["loss_weight"],
                    mean,
                    std,
                    eps_u=eps_u,
                    eps_p=eps_p,
                ).mean()
                count = int(prediction.shape[0])
                if train:
                    (loss * (count / batch_size)).backward()
                total_loss += float(loss.detach()) * count
                total_persistence += float(persistence.detach()) * count
                samples += count
            if train:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            if use_cuda:
                end_event.record()
                torch.cuda.synchronize()
                total_compute_ms += start_event.elapsed_time(end_event)
            if progress_path is not None and (batch_index == 1 or batch_index % 10 == 0):
                write_json(
                    progress_path,
                    {
                        "phase": phase,
                        "batch": batch_index,
                        "max_batches": max_batches,
                        "samples": samples,
                        "mean_loss": total_loss / samples,
                    },
                )
    n_steps = max(batch_index - 1, 1)
    return {
        "loss": total_loss / samples,
        "persistence_loss": total_persistence / samples,
        "samples": samples,
        "data_time_s": total_data_s,
        "compute_cuda_ms": total_compute_ms,
        "n_steps": n_steps,
    }


def rollout_split(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    horizon: int,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict[str, object]:
    """Autoregressive rollout with de-normalised velocity/pressure/overall/balanced.

    Volume and surface GT are merged into one non-overlapping target (the senior
    masks never share a cell), so each step reports a single set of split metrics.
    """
    model.eval()
    results = []
    keys = ("velocity", "pressure", "overall", "balanced")
    with torch.no_grad():
        for trajectory in dataset.trajectories:
            arrays = dataset.trajectory_arrays(trajectory)
            query_xyz = arrays["query_xyz"].unsqueeze(0).to(device)
            current = arrays["state"][0].unsqueeze(0).to(device)
            weight = arrays["loss_weight"].to(device).unsqueeze(0)
            per_step = {key: [] for key in keys}
            for time_index in range(min(horizon, trajectory.frames - 1)):
                state_mask = arrays["state_mask"][time_index].unsqueeze(0).to(device)
                current = current * state_mask.unsqueeze(-1).to(current.dtype)
                prediction = model(
                    query_xyz,
                    arrays["static_fx"][time_index + 1].unsqueeze(0).to(device),
                    current,
                    arrays["boundary_feat"][time_index].unsqueeze(0).to(device),
                )
                vol_tgt = arrays["volume_state"][time_index + 1].unsqueeze(0).to(device)
                vol_mask = arrays["volume_mask"][time_index + 1].unsqueeze(0).to(device)
                sur_tgt = arrays["surface_state"][time_index + 1].unsqueeze(0).to(device)
                sur_mask = arrays["surface_mask"][time_index + 1].unsqueeze(0).to(device)
                merged_mask = (vol_mask | sur_mask).to(torch.bool)
                merged_tgt = torch.where(vol_mask.unsqueeze(-1), vol_tgt, sur_tgt)
                velocity, pressure, overall, balanced = relative_l2_breakdown_torch(
                    prediction, merged_tgt, merged_mask, weight, mean, std
                )
                per_step["velocity"].append(float(velocity.item()))
                per_step["pressure"].append(float(pressure.item()))
                per_step["overall"].append(float(overall.item()))
                per_step["balanced"].append(float(balanced.item()))
                current = prediction
            results.append(
                {
                    "trajectory_id": trajectory.trajectory_id,
                    "velocity_mean": float(np.mean(per_step["velocity"])),
                    "pressure_mean": float(np.mean(per_step["pressure"])),
                    "overall_mean": float(np.mean(per_step["overall"])),
                    "balanced_mean": float(np.mean(per_step["balanced"])),
                    "velocity_final": per_step["velocity"][-1],
                    "pressure_final": per_step["pressure"][-1],
                    "overall_final": per_step["overall"][-1],
                    "steps": len(per_step["velocity"]),
                }
            )
    summary = {key: float(np.mean([row[f"{key}_mean"] for row in results])) for key in keys}
    summary["trajectories"] = results
    return summary


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def train(
    model: torch.nn.Module,
    train_dataset,
    validation_dataset,
    test_dataset,
    *,
    device: torch.device,
    output_dir: str | Path,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    validation_rollout_steps: int = 100,
    max_train_batches: int | None = None,
    max_validation_batches: int | None = None,
    max_test_batches: int | None = None,
    test_rollout_steps: int = 199,
    microbatch_size: int | None = None,
    resume: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    model.to(device)
    mean = torch.as_tensor(train_dataset.normalizer.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(train_dataset.normalizer.std, dtype=torch.float32, device=device)
    eps_u = float(getattr(train_dataset.normalizer, "eps_u", 1.0e-8))
    eps_p = float(getattr(train_dataset.normalizer, "eps_p", 1.0e-8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    history_path = output_dir / "history.json"
    last_checkpoint_path = output_dir / "checkpoint_last.pt"
    best_checkpoint_path = output_dir / "checkpoint_best.pt"
    history: list[dict] = []
    best_value = float("inf")
    best_epoch = 0
    start_epoch = 1
    if resume and history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            start_epoch = int(history[-1]["epoch"]) + 1
    if resume and last_checkpoint_path.exists():
        checkpoint = torch.load(last_checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_value = float(checkpoint.get("best_validation_loss", best_value))
        best_epoch = int(checkpoint.get("best_epoch", checkpoint.get("epoch", 0)))
        start_epoch = max(start_epoch, int(checkpoint.get("epoch", 0)) + 1)
    elif resume and best_checkpoint_path.exists():
        checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        best_value = float(checkpoint.get("validation_loss", best_value))
        best_epoch = int(checkpoint.get("epoch", 0))
    started = time.perf_counter()
    for epoch in range(start_epoch, max_epochs + 1):
        progress_path = output_dir / "progress.json"
        train_metrics = one_step_epoch(
            model,
            train_loader,
            device,
            optimizer,
            mean=mean,
            std=std,
            eps_u=eps_u,
            eps_p=eps_p,
            max_batches=max_train_batches,
            microbatch_size=microbatch_size,
            progress_path=progress_path,
            phase=f"train_epoch_{epoch}",
        )
        validation_metrics = one_step_epoch(
            model,
            validation_loader,
            device,
            mean=mean,
            std=std,
            eps_u=eps_u,
            eps_p=eps_p,
            max_batches=max_validation_batches,
            microbatch_size=microbatch_size,
            progress_path=progress_path,
            phase=f"validation_epoch_{epoch}",
        )
        rollout = rollout_split(model, validation_dataset, device, validation_rollout_steps, mean=mean, std=std)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_persistence_loss": train_metrics["persistence_loss"],
            "validation_loss": validation_metrics["loss"],
            "validation_persistence_loss": validation_metrics["persistence_loss"],
            "train_data_time_s": train_metrics["data_time_s"],
            "train_compute_cuda_ms": train_metrics["compute_cuda_ms"],
            "validation_data_time_s": validation_metrics["data_time_s"],
            "validation_compute_cuda_ms": validation_metrics["compute_cuda_ms"],
            "validation_rollout_velocity": rollout["velocity"],
            "validation_rollout_pressure": rollout["pressure"],
            "validation_rollout_overall": rollout["overall"],
            "validation_rollout_balanced": rollout["balanced"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        write_json(history_path, history)
        if row["validation_loss"] < best_value:
            best_value = row["validation_loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": best_value,
                },
                best_checkpoint_path,
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_validation_loss": best_value,
            },
            last_checkpoint_path,
        )
        if epoch - best_epoch >= patience:
            break
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    summary = {
        "status": "completed",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_value,
        "test_one_step": one_step_epoch(
            model,
            DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0),
            device,
            mean=mean,
            std=std,
            eps_u=eps_u,
            eps_p=eps_p,
            max_batches=max_test_batches,
            microbatch_size=microbatch_size,
            progress_path=output_dir / "progress.json",
            phase="test_one_step",
        ),
        "test_full_cycle_rollout": rollout_split(model, test_dataset, device, test_rollout_steps, mean=mean, std=std),
    }
    write_json(output_dir / "summary.json", summary)
    return summary
