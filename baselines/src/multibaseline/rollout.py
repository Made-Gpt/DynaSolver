"""Autoregressive rollout evaluation shared by the persistent trainers."""

from __future__ import annotations

from collections import OrderedDict

import torch

from .losses import (
    relative_l2_breakdown_torch,
    weighted_relative_l2,
)

# Same reporting depths as the main experiment
# (``ROLLOUT_REPORT_DEPTHS = (1, 4, 10, 25, 50, 100)``); depths beyond the
# available horizon are skipped.
# 15 is included because the baseline timeline steps 6 source frames per
# transition, so 15 baseline steps = 90 source frames = the main experiment's
# 89-step (1-frame-per-step) rollout horizon.
ROLLOUT_REPORT_DEPTHS: tuple[int, ...] = (1, 4, 10, 15, 25, 50, 100)

#: CSV columns every trainer writes for the rollout validation.
ROLLOUT_CSV_FIELDS: tuple[str, ...] = (
    "validation_rollout_relative_l2",
    "validation_rollout_relative_l2_final",
    "validation_rollout_velocity",
    "validation_rollout_pressure",
    "validation_rollout_overall",
    "validation_rollout_balanced",
    "validation_rollout_velocity_final",
    "validation_rollout_pressure_final",
    "validation_rollout_overall_final",
    "validation_rollout_balanced_final",
    "validation_rollout_relL2_at_1",
    "validation_rollout_relL2_at_4",
    "validation_rollout_relL2_at_10",
    "validation_rollout_relL2_at_15",
    "validation_rollout_relL2_at_25",
    "rollout_steps",
    "rollout_trajs",
)


def rollout_csv_row(metrics: dict[str, float]) -> dict[str, float]:
    """Map the rollout metric dict onto the CSV columns (NaN when disabled)."""
    nan = float("nan")
    return {
        "validation_rollout_relative_l2": metrics.get("relative_l2_mean", nan),
        "validation_rollout_relative_l2_final": metrics.get("relative_l2_final", nan),
        "validation_rollout_velocity": metrics.get("velocity_mean", nan),
        "validation_rollout_pressure": metrics.get("pressure_mean", nan),
        "validation_rollout_overall": metrics.get("overall_mean", nan),
        "validation_rollout_balanced": metrics.get("balanced_mean", nan),
        "validation_rollout_velocity_final": metrics.get("velocity_final", nan),
        "validation_rollout_pressure_final": metrics.get("pressure_final", nan),
        "validation_rollout_overall_final": metrics.get("overall_final", nan),
        "validation_rollout_balanced_final": metrics.get("balanced_final", nan),
        "validation_rollout_relL2_at_1": metrics.get("relative_l2_at_1", nan),
        "validation_rollout_relL2_at_4": metrics.get("relative_l2_at_4", nan),
        "validation_rollout_relL2_at_10": metrics.get("relative_l2_at_10", nan),
        "validation_rollout_relL2_at_15": metrics.get("relative_l2_at_15", nan),
        "validation_rollout_relL2_at_25": metrics.get("relative_l2_at_25", nan),
        "rollout_steps": metrics.get("steps", 0.0),
        "rollout_trajs": metrics.get("n_trajs", 0.0),
    }


def _trajectory_groups(dataset, indices=None):
    """Trajectory -> (complete sample list ordered by time, robot name).

    ``indices`` only selects *which* trajectories are eligible; the sample
    lists returned are always the trajectory's full timeline.  That keeps the
    AR rollout independent of ``--selection-samples`` (which subsamples the
    one-step validation set and can leave a single sample per trajectory).
    """
    full: "OrderedDict[str, list[tuple[int, int]]]" = OrderedDict()
    robots: dict[str, str] = {}
    for index, (record, time_index) in enumerate(dataset.samples):
        full.setdefault(record.trajectory_id, []).append((int(time_index), int(index)))
        robots.setdefault(record.trajectory_id, record.hdf5_path.parent.name)
    if indices is None:
        keep_ids = list(full)
    else:
        keep_ids = []
        seen: set[str] = set()
        for index in indices:
            record, _time = dataset.samples[int(index)]
            if record.trajectory_id not in seen:
                seen.add(record.trajectory_id)
                keep_ids.append(record.trajectory_id)
    return {tid: (sorted(full[tid]), robots[tid]) for tid in keep_ids}


def select_rollout_trajectories(dataset, indices, max_trajs: int = 0):
    """Pick trajectories for the rollout, spread evenly across robots.

    ``max_trajs <= 0`` keeps every trajectory.  Otherwise each robot
    contributes the same number of trajectories (at least one) until the budget
    is used, so a rollout does not collapse onto one robot.
    """
    grouped = _trajectory_groups(dataset, indices)
    if max_trajs <= 0 or max_trajs >= len(grouped):
        return grouped
    by_robot: "OrderedDict[str, list[str]]" = OrderedDict()
    for tid, (_items, robot) in grouped.items():
        by_robot.setdefault(robot, []).append(tid)
    per_robot = max(1, int(max_trajs) // max(len(by_robot), 1))
    keep: list[str] = []
    for robot in by_robot:
        keep.extend(by_robot[robot][:per_robot])
    for robot in by_robot:  # top up if the per-robot budget under-filled
        for tid in by_robot[robot][per_robot:]:
            if len(keep) >= max_trajs:
                break
            keep.append(tid)
        if len(keep) >= max_trajs:
            break
    return {tid: grouped[tid] for tid in keep[:max_trajs]}


def rollout_target(sample, source: str = "benchmark"):
    """Select the released test field or the training-time supervision targets."""
    if source == "benchmark":
        return sample["target_state"], sample["target_mask"]
    if source != "selection":
        raise ValueError(f"Unknown target source: {source}")
    volume = sample["volume_mask"]
    surface = sample["surface_mask"]
    target = torch.where(volume.unsqueeze(-1), sample["volume_target"], sample["surface_target"])
    return target, volume | surface


def resolve_history_frames(model, dataset) -> int:
    """How many frames the model consumes as ``previous_state``.

    Most arms take a single frame, but the radius-graph GNS takes
    ``history`` frames (MGN takes 1).  The rollout has to feed back exactly the
    same structure it was trained on: feeding a single frame to a 5-frame model
    makes the model tile that one frame into a frozen history
    (``radius_mgn_gns.RadiusGraphSurrogate._pack_previous``), which silently
    moves the input off the training distribution and makes the rollout blow up.
    """
    value = getattr(model, "history", None)
    if value is None:
        value = getattr(dataset, "state_history", 1)
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = 1
    return max(value, 1)


def _seed_history(previous_state: torch.Tensor) -> list[torch.Tensor]:
    """Split the dataset's warmup ``previous_state`` into per-frame tensors.

    ``previous_state`` is ``[H, N, C]`` when the dataset provides a warmup
    window and ``[N, C]`` otherwise.
    """
    if previous_state.ndim == 3:
        return [previous_state[i].detach().cpu() for i in range(previous_state.shape[0])]
    return [previous_state.detach().cpu()]


def _stack_history(buffer: list[torch.Tensor], history_frames: int) -> torch.Tensor | None:
    """Return ``[H, N, C]`` (or ``None`` when a single frame is enough)."""
    if history_frames <= 1:
        return None
    if not buffer:
        return None
    padded = buffer
    if len(buffer) < history_frames:  # warmup shorter than the window: clamp
        padded = [buffer[0]] * (history_frames - len(buffer)) + list(buffer)
    return torch.stack(padded[-history_frames:], dim=0)


@torch.no_grad()
def rollout_metrics_batched(
    model: torch.nn.Module,
    dataset,
    indices,
    device: torch.device,
    run_batch,
    *,
    horizon: int | None = None,
    max_trajs: int = 0,
    num_workers: int = 0,
    batch_size: int = 4,
    depths: tuple[int, ...] = ROLLOUT_REPORT_DEPTHS,
) -> dict[str, float]:
    """Batched autoregressive rollout over whole trajectories.

    Each trajectory is rolled forward with its own predictions fed back as
    ``previous_state``; trajectories are processed ``batch_size`` at a time
    through the caller's batched forward (``run_batch(model, samples, device)``
    -> ``[B, N, C]``), so the cost stays close to one extra evaluation pass.
    Sample preparation reuses the worker-based trajectory-group stream, so a
    trajectory payload is decompressed once.

    Metrics mirror the main experiment: mean over trajectories of the
    per-trajectory mean relative L2 (``relative_l2_mean``), plus final step,
    first step, and values at the reporting depths.
    """
    was_training = model.training
    model.eval()
    normalizer = getattr(dataset, "normalizer", None)
    mean = (
        torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
        if normalizer is not None
        else None
    )
    std = (
        torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)
        if normalizer is not None
        else None
    )
    try:
        grouped = select_rollout_trajectories(dataset, indices, max_trajs)
        selected = [tid for tid, (_items, _robot) in grouped.items() if len(grouped[tid][0]) >= 2]
        if not selected:
            print("[rollout] no trajectory with >=2 samples; skipping", flush=True)
            return {}
        load_indices: list[int] = []
        for tid in selected:
            items, _robot = grouped[tid]
            load_indices.extend(index for _time, index in items)

        from .persistent_graph_dataset import iter_sample_groups

        buffer: list[dict] = []          # pending per-trajectory sample lists
        per_traj_step = {
            key: {} for key in ("velocity", "pressure", "overall", "balanced")
        }
        steps_seen: list[int] = []
        n_done = 0

        def run_chunk(chunk: list[list[dict]]) -> None:
            nonlocal n_done
            # Sample k covers transition (frame k -> frame k+1): step k feeds
            # frame k (GT for k=0, the model's own prediction afterwards) and is
            # scored against that sample's target_state, i.e. frame k+1.
            steps = min(len(group) for group in chunk)
            if horizon is not None and horizon > 0:
                steps = min(steps, int(horizon))
            if steps < 1:
                return
            steps_seen.append(steps)
            base = n_done
            n_done += len(chunk)
            # Per-trajectory rolling window of frames.  Seeded from the
            # dataset's own warmup history (ground truth), then extended with
            # this trajectory's own predictions.
            history_frames = resolve_history_frames(model, dataset)
            histories: dict[int, list[torch.Tensor]] = {
                slot: _seed_history(group[0]["previous_state"])
                for slot, group in enumerate(chunk)
            }
            for k in range(steps):
                samples = []
                for slot, group in enumerate(chunk):
                    sample = dict(group[k])
                    if k > 0:
                        stacked = _stack_history(histories[slot], history_frames)
                        sample["previous_state"] = (
                            stacked if stacked is not None else histories[slot][-1]
                        )
                    samples.append(sample)
                prediction = run_batch(model, samples, device)
                if prediction.ndim == 2:
                    prediction = prediction.unsqueeze(0)
                for slot, group in enumerate(chunk):
                    target_sample = group[k]
                    weight = target_sample["weight"].to(device).unsqueeze(0)
                    key = base + slot
                    if mean is not None and "volume_target" in target_sample:
                        merged_tgt, merged_mask = rollout_target(target_sample, "selection")
                        vel, pres, overall, balanced = relative_l2_breakdown_torch(
                            prediction[slot : slot + 1],
                            merged_tgt[None].to(device),
                            merged_mask[None].to(device),
                            weight,
                            mean,
                            std,
                        )
                        per_traj_step["velocity"].setdefault(key, []).append(float(vel.item()))
                        per_traj_step["pressure"].setdefault(key, []).append(float(pres.item()))
                        per_traj_step["overall"].setdefault(key, []).append(float(overall.item()))
                        per_traj_step["balanced"].setdefault(key, []).append(float(balanced.item()))
                    else:
                        target = target_sample["target_state"].to(device).unsqueeze(0)
                        mask = target_sample["target_mask"].to(device).unsqueeze(0)
                        rel = weighted_relative_l2(
                            prediction[slot : slot + 1], target, mask, weight
                        )
                        per_traj_step["overall"].setdefault(key, []).append(
                            float(rel.detach().cpu()[0])
                        )
                    window = histories[slot]
                    window.append(prediction[slot].detach().cpu())
                    if len(window) > history_frames:
                        del window[0]

        for group in iter_sample_groups(dataset, load_indices, num_workers=num_workers):
            buffer.append(group)
            if len(buffer) >= max(int(batch_size), 1):
                run_chunk(buffer)
                buffer = []
        if buffer:
            run_chunk(buffer)

        metrics: dict[str, float] = {}
        overall_traces: list[list[float]] = []
        n_trajs = 0
        for group_key in ("velocity", "pressure", "overall", "balanced"):
            traces = [per_traj_step[group_key][i] for i in sorted(per_traj_step[group_key])]
            traces = [t for t in traces if t]
            if not traces:
                continue
            n_trajs = max(n_trajs, len(traces))
            means = [sum(t) / len(t) for t in traces]
            finals = [t[-1] for t in traces]
            metrics[f"{group_key}_mean"] = sum(means) / len(means)
            metrics[f"{group_key}_final"] = sum(finals) / len(finals)
            if group_key == "overall":
                overall_traces = traces
        if not overall_traces:
            print("[rollout] no rollout steps produced; skipping", flush=True)
            return {}
        metrics["relative_l2_mean"] = metrics["overall_mean"]
        metrics["relative_l2_final"] = metrics["overall_final"]
        metrics["relative_l2_ar0"] = sum(t[0] for t in overall_traces) / len(overall_traces)
        metrics["n_trajs"] = float(n_trajs)
        metrics["steps"] = float(
            min(steps_seen) if steps_seen else min(len(t) for t in overall_traces)
        )
        for depth in depths:
            values = [t[depth - 1] for t in overall_traces if len(t) >= depth]
            if values:
                metrics[f"relative_l2_at_{depth}"] = sum(values) / len(values)
        return metrics
    finally:
        model.train(was_training)


def maybe_rollout_metrics(args, model, dataset, indices, device, run_batch, num_workers: int = 0):
    """Run the batched rollout when ``--validation-rollout-steps`` is non-zero.

    ``0`` disables it, a negative value rolls the full trajectory, a positive
    value caps the horizon.
    """
    steps = int(getattr(args, "validation_rollout_steps", 0) or 0)
    if steps == 0:
        return {}
    return rollout_metrics_batched(
        model,
        dataset,
        indices,
        device,
        run_batch,
        horizon=None if steps < 0 else steps,
        max_trajs=int(getattr(args, "validation_rollout_max_trajs", 0) or 0),
        num_workers=int(num_workers),
        batch_size=int(getattr(args, "validation_rollout_batch_size", 0) or 4),
    )


def rollout_relative_l2(
    model: torch.nn.Module,
    dataset,
    run_sample,
    device: torch.device,
    *,
    max_trajs: int | None = None,
    horizon: int | None = None,
) -> dict[str, float]:
    """Roll each trajectory through its stored transitions, feeding predictions back.

    Returns mean/final relative-L2 over trajectories.  ``max_trajs`` limits the
    number of trajectories (for cheap per-epoch logging); ``horizon`` limits the
    number of steps per trajectory.
    """
    was_training = model.training
    model.eval()
    groups: dict[str, list[tuple[int, int]]] = {}
    for index, (record, time_index) in enumerate(dataset.samples):
        groups.setdefault(record.trajectory_id, []).append((int(time_index), index))

    means: list[float] = []
    finals: list[float] = []
    used = 0
    with torch.no_grad():
        for trajectory_id in sorted(groups):
            if max_trajs is not None and used >= int(max_trajs):
                break
            items = sorted(groups[trajectory_id])
            if horizon is not None:
                items = items[: int(horizon)]
            history_frames = resolve_history_frames(model, dataset)
            window: list[torch.Tensor] = []
            steps: list[float] = []
            for step, (_time_index, sample_index) in enumerate(items):
                sample = dataset[sample_index]
                if step == 0:
                    window = _seed_history(sample["previous_state"])
                else:
                    sample = dict(sample)
                    stacked = _stack_history(window, history_frames)
                    sample["previous_state"] = (
                        stacked if stacked is not None else window[-1]
                    )
                prediction = run_sample(model, sample, device)
                target = sample["target_state"].to(device)
                mask = sample["target_mask"].to(device)
                weight = sample["weight"].to(device)
                rel = weighted_relative_l2(
                    prediction.unsqueeze(0),
                    target.unsqueeze(0),
                    mask.unsqueeze(0),
                    weight.unsqueeze(0),
                )
                steps.append(float(rel.detach().cpu()))
                window.append(prediction.detach().cpu())
                if len(window) > history_frames:
                    del window[0]
            if steps:
                means.append(sum(steps) / len(steps))
                finals.append(steps[-1])
            used += 1
    model.train(was_training)
    return {
        "relative_l2_mean": (sum(means) / len(means)) if means else float("nan"),
        "relative_l2_final": (sum(finals) / len(finals)) if finals else float("nan"),
        "n_trajs": float(used),
    }


def maybe_rollout(args, model, dataset, run_sample, device) -> float:
    """Per-epoch rollout logging driven by CLI flags; NaN when disabled."""
    steps = int(getattr(args, "validation_rollout_steps", 0) or 0)
    if steps <= 0:
        return float("nan")
    max_trajs = int(getattr(args, "validation_rollout_max_trajs", 0) or 0) or None
    result = rollout_relative_l2(
        model,
        dataset,
        run_sample,
        device,
        max_trajs=max_trajs,
        horizon=steps,
    )
    return float(result["relative_l2_mean"])
