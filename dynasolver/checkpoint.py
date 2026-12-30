"""Checkpoint loading, state encoding, and trajectory loading for DynaSolver."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml

_DYNASOLVER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DYNASOLVER_DIR.parent
for _p in (str(_REPO_ROOT), str(_DYNASOLVER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_provider.dynamic_cfd import DynamicStateNormalizer
from models.TemporalTransolver import Model as TemporalModel


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def encode_state(
    normalizer: DynamicStateNormalizer,
    raw: np.ndarray,
    mask: np.ndarray,
    speed: float | None = None,
) -> np.ndarray:
    """Match TemporalCFDWindowDataset: per-traj U_inf via u_ref_m_per_s=speed."""
    out = np.zeros((raw.shape[0], normalizer.state_dim), dtype=np.float32)
    if np.any(mask):
        out[mask] = normalizer.encode(raw[mask], u_ref_m_per_s=speed)
    return out


def make_model_args(cfg_model: dict) -> Namespace:
    use_long = bool(cfg_model.get("use_long_memory", True))
    placement = str(
        cfg_model.get(
            "long_memory_placement",
            "per_layer" if use_long else "none",
        )
    )
    return Namespace(
        model="TemporalTransolver",
        fun_dim=int(cfg_model.get("fun_dim", 11)),
        space_dim=int(cfg_model.get("space_dim", 3)),
        state_dim=int(cfg_model["state_dim"]),
        boundary_dim=int(cfg_model.get("boundary_dim", 8)),
        n_hidden=int(cfg_model.get("n_hidden", 256)),
        n_heads=int(cfg_model.get("n_heads", 8)),
        n_layers=int(cfg_model.get("n_layers", 8)),
        mlp_ratio=int(cfg_model.get("mlp_ratio", 2)),
        out_dim=int(cfg_model["state_dim"]),
        slice_num=int(cfg_model.get("slice_num", 32)),
        dropout=float(cfg_model.get("dropout", 0.0)),
        act=str(cfg_model.get("act", "gelu")),
        geotype=str(cfg_model.get("geotype", "unstructured")),
        shapelist=None,
        checkpoint=False,
        unified_pos=False,
        window_frames=int(cfg_model.get("window_frames", 4)),
        use_long_memory=use_long,
        long_memory_placement=placement,
        mid_long_after_layer=int(cfg_model.get("mid_long_after_layer", 4)),
        use_short_window=bool(cfg_model.get("use_short_window", True)),
        use_rope=bool(cfg_model.get("use_rope", True)),
        short_scale_init=float(cfg_model.get("short_scale_init", 1.0e-3)),
        long_scale_init=float(cfg_model.get("long_scale_init", 1.0e-3)),
        use_temporal_scale_gate=bool(cfg_model.get("use_temporal_scale_gate", False)),
        use_boundary_feat=bool(cfg_model.get("use_boundary_feat", True)),
        use_hist_state_embed=bool(cfg_model.get("use_hist_state_embed", True)),
        slice_mode=str(cfg_model.get("slice_mode", "legacy")),
        use_flash_attn=bool(cfg_model.get("use_flash_attn", False)),
        branch_mode=str(cfg_model.get("branch_mode", "unified")),
        cross_vs_scale_init=float(cfg_model.get("cross_vs_scale_init", 0.0)),
        share_cross_weights=bool(cfg_model.get("share_cross_weights", False)),
        use_sv_cross=bool(cfg_model.get("use_sv_cross", True)),
        point_decoder_layers=int(cfg_model.get("point_decoder_layers", 0)),
    )


def load_trajectory_arrays(
    hdf5_path: Path,
    *,
    point_indices: np.ndarray,
    normalizer: DynamicStateNormalizer,
    speed: float | None,
    fluid_only: bool = True,
) -> dict[str, Any]:
    # h5py fancy indexing requires strictly increasing indices.
    point_indices = np.asarray(point_indices, dtype=np.int64)
    order = np.argsort(point_indices)
    sorted_indices = point_indices[order]
    with h5py.File(hdf5_path, "r") as handle:
        points = np.asarray(handle["points_world_m"], dtype=np.float32)[sorted_indices]
        query = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)[sorted_indices]
        base_weight = np.asarray(handle["loss_weight"], dtype=np.float32)[sorted_indices]
        frames = int(handle["state_raw"].shape[0])
        static = np.asarray(handle["static_fx"][:, sorted_indices], dtype=np.float32)
        b_name = "boundary_feat_kf20" if "boundary_feat_kf20" in handle else "boundary_feat"
        boundary = np.asarray(handle[b_name][:, sorted_indices], dtype=np.float32)
        valid = np.asarray(handle["valid_mask"][:, sorted_indices], dtype=bool)
        fluid = np.asarray(handle["fluid_mask"][:, sorted_indices], dtype=bool)
        raw = np.asarray(handle["state_raw"][:, sorted_indices], dtype=np.float32)
        times = np.asarray(handle["times"], dtype=np.float64)
        # Prefer flat (T, N) mask. Grid (T, nx, ny, nz) cannot be fancy-indexed
        # by volume point ids (would hit the nx axis, e.g. 0..51 on g52).
        surface_mask = None
        if "surface_mask_flat" in handle:
            surface_mask = np.asarray(
                handle["surface_mask_flat"][:, sorted_indices], dtype=bool
            )
        elif "surface_mask" in handle:
            sm = handle["surface_mask"]
            if sm.ndim == 2:
                surface_mask = np.asarray(sm[:, sorted_indices], dtype=bool)
            elif sm.ndim == 4:
                flat = np.asarray(sm, dtype=bool).reshape(sm.shape[0], -1)
                surface_mask = flat[:, sorted_indices]
            else:
                raise ValueError(
                    f"unsupported surface_mask ndim={sm.ndim} in {hdf5_path}"
                )

    # Restore original subset order so it matches training/eval subsets.
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    points = points[inv]
    query = query[inv]
    base_weight = base_weight[inv]
    static = static[:, inv]
    boundary = boundary[:, inv]
    valid = valid[:, inv]
    fluid = fluid[:, inv]
    raw = raw[:, inv]
    if surface_mask is not None:
        surface_mask = surface_mask[:, inv]

    active = valid & fluid if fluid_only else valid
    state = np.stack(
        [encode_state(normalizer, raw[t], active[t], speed) for t in range(frames)],
        axis=0,
    )
    out = {
        "points": points,
        "query_xyz": query,
        "base_weight": base_weight,
        "static_fx": static,
        "boundary_feat": boundary,
        "valid": valid,
        "fluid": fluid,
        "state": state,
        "raw": raw,
        "times": times,
        "frames": frames,
    }
    if surface_mask is not None:
        out["surface_mask"] = surface_mask
    return out


@torch.no_grad()
def load_temporal_model(
    run_dir: Path,
    device: torch.device,
    *,
    checkpoint: str = "checkpoint_best_rollout.pt",
) -> tuple[TemporalModel, dict, DynamicStateNormalizer, dict]:
    """Load model + config + normalizer + run_manifest from a checkpoint directory."""
    run_dir = Path(run_dir)
    manifest = load_json(run_dir / "run_manifest.json")
    snap = run_dir / "config.snapshot.yaml"
    cfg_path = snap if snap.is_file() else Path(str(manifest.get("config") or ""))
    if not cfg_path.is_absolute() and not cfg_path.is_file():
        cfg_path = run_dir / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"config.snapshot.yaml / manifest config missing under {run_dir}"
        )
    cfg = load_yaml(cfg_path)
    model = TemporalModel(make_model_args(cfg["model"])).to(device)
    ckpt_path = run_dir / checkpoint
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    normalizer = DynamicStateNormalizer.from_dict(load_json(run_dir / "normalizer.json"))
    return model, cfg, normalizer, manifest
