"""Compatibility wrapper for reference's mismatched V0 training entrypoint."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Iterable


_SOURCE = Path(__file__).resolve().parents[3] / "dynasolver" / "dynamic_cfd" / "training.py"
_SPEC = importlib.util.spec_from_file_location("dynasolver_training_compat_source", _SOURCE)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

weighted_masked_mse = _MODULE.weighted_masked_mse
weighted_relative_l2 = _MODULE.weighted_relative_l2
rollout_trajectory = _MODULE.rollout_trajectory


def run_one_step_epoch(
    model,
    batches: Iterable[dict[str, Any]],
    device,
    optimizer=None,
    max_grad_norm=None,
    *,
    record_transition_metadata: bool = False,
    wind_loss_weights=None,
    wind_loss_scales=None,
):
    """Call the checked-in implementation and expose the newer metadata shape."""
    del wind_loss_weights, wind_loss_scales
    captured: list[dict[str, Any]] = []

    def capture():
        for raw in batches:
            if record_transition_metadata:
                trajectory = raw.get("trajectory_id")
                time_index = raw.get("time_index")
                sample_index = raw.get("sample_index")
                if trajectory is not None:
                    if hasattr(trajectory, "__len__") and not isinstance(trajectory, str):
                        trajectory = trajectory[0]
                    if hasattr(time_index, "reshape"):
                        time_index = int(time_index.reshape(-1)[0].item())
                    if hasattr(sample_index, "reshape"):
                        sample_index = int(sample_index.reshape(-1)[0].item())
                    captured.append(
                        {
                            "trajectory_id": str(trajectory),
                            "time_index": time_index,
                            "sample_index": sample_index,
                        }
                    )
            yield raw

    result = _MODULE.run_one_step_epoch(
        model,
        capture(),
        device,
        optimizer,
        max_grad_norm=max_grad_norm,
    )
    if record_transition_metadata:
        result["transitions"] = captured or [{
            "trajectory_id": "unknown",
            "time_index": -1,
            "sample_index": -1,
        }]
    return result
