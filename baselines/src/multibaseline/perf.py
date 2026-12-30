"""Speed switches shared by the baseline trainers.

``enable_fast_math`` turns on TF32 matmuls (A100/A800 support it in hardware)
plus cuDNN autotuning.  TF32 keeps the fp32 storage/accumulate path but rounds
the multiply inputs to 10 mantissa bits; for these point-cloud regressors that
is a ~1e-3 relative perturbation and typically buys 1.5-3x on the attention /
MLP matmuls that dominate the heavy baselines.  It is toggleable per run
(``--no-tf32``) and recorded in ``run_manifest.json``.
"""

from __future__ import annotations


def enable_fast_math(tf32: bool = True) -> dict:
    import torch

    state = {
        "cudnn_benchmark": True,
        "tf32_matmul": False,
        "tf32_cudnn": False,
    }
    torch.backends.cudnn.benchmark = True
    if tf32:
        # PyTorch >= 2.x gates TF32 behind these flags.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        state["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        state["tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
    return state


def selection_indices(
    samples, indices: list[int], max_samples: int, seed: int = 0
) -> list[int]:
    """Subsample for per-epoch checkpoint selection, as **contiguous prefixes**.

    Sampling transitions independently would break any prefix / rollout based
    metric: a W=4 clip window or an autoregressive rollout needs consecutive
    frames starting at the beginning of a trajectory.  So instead of scattering
    single transitions we keep, for every trajectory, its first ``per``
    transitions - the same total budget, but every selected sample still has its
    full prefix available (frames 0..k) for window- or rollout-shaped metrics.

    ``samples`` is ``dataset.samples`` (a list of ``(record, seq_pos)``), used to
    group indices by trajectory.  The final reported test metrics always use the
    full split; this only decides which epoch wins.
    """
    if max_samples <= 0 or max_samples >= len(indices):
        return list(indices)
    by_trajectory: dict[int, list[tuple[int, int]]] = {}
    for index in indices:
        record, seq_pos = samples[index]
        by_trajectory.setdefault(id(record), []).append((int(seq_pos), int(index)))
    per_trajectory = max(1, int(max_samples) // max(len(by_trajectory), 1))
    keep: list[int] = []
    for items in by_trajectory.values():
        items.sort()  # ascending seq_pos -> a contiguous prefix
        keep.extend(index for _pos, index in items[:per_trajectory])
    return sorted(keep)
