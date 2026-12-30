"""Official Transolver wired to the WaterLily persistent contract.

Upstream: Transolver (ICML 2024) — ``thuml/Transolver``.  The publication code
also ships inside this account's IPC-GeoPT checkout, and we import it from there
instead of vendoring a second copy so the numbers stay traceable to one file:

    vendor/GeoPT/models/Transolver.py
    vendor/GeoPT/layers/Physics_Attention.py

The run manifest records that root path so a run can be traced back to the exact
source tree.

Two deviations from upstream, both deliberate and documented in the manifest:

1. ``timm`` is optional.  Upstream does ``from timm.layers import trunc_normal_``
   only for weight init; when timm is unavailable we shim the symbol with
   ``torch.nn.init.trunc_normal_`` (identical semantics).
2. Upstream predicts the field directly; here the model predicts a **residual**
   (``previous_state + delta``) like every other persistent baseline in this
   workspace, so the comparison is apples to apples.

Geometry: our point set is a fixed 18x18x36 lattice (11664 points) that every
frame of a robot shares, so the cheapest faithful configuration is the official
``unstructured`` (``Physics_Attention_Irregular_Mesh``) path, which slices in
*feature* space and therefore needs no neighbour search at all.  The
``structured_3D`` path is available too but needs ``unified_pos`` buffers.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

#: Local checkout that carries the official publication code.
GEOPT_ROOT = Path(os.environ.get("GEOPT_ROOT", str(Path(__file__).resolve().parents[2] / "vendor" / "GeoPT")))


def _ensure_timm() -> None:
    """Allow importing Transolver without the optional ``timm`` dependency."""
    try:  # pragma: no cover - depends on the runtime environment
        import timm.layers  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    timm = types.ModuleType("timm")
    layers = types.ModuleType("timm.layers")

    def trunc_normal_(tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0,
                      b: float = 2.0):
        return torch.nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

    layers.trunc_normal_ = trunc_normal_
    timm.layers = layers
    sys.modules["timm"] = timm
    sys.modules["timm.layers"] = layers


def _load_official_model():
    _ensure_timm()
    root = str(GEOPT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.Transolver import Model as OfficialTransolver  # noqa: E402

    return OfficialTransolver


class TransolverWaterLily(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    def __init__(
        self,
        *,
        fun_dim: int = 16,
        space_dim: int = 3,
        out_dim: int = 4,
        n_hidden: int = 128,
        n_layers: int = 8,
        n_heads: int = 8,
        slice_num: int = 64,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        act: str = "gelu",
        geotype: str = "unstructured",
        shapelist: tuple[int, int, int] | None = None,
        unified_pos: bool = False,
        ref: int = 8,
        checkpoint: bool = False,
        residual: bool = True,
        mesh_shape: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        if geotype != "unstructured" and shapelist is None:
            raise ValueError("structured geotypes need an explicit shapelist")
        official = _load_official_model()
        args = SimpleNamespace(
            fun_dim=int(fun_dim),
            space_dim=int(space_dim),
            n_hidden=int(n_hidden),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            slice_num=int(slice_num),
            mlp_ratio=int(mlp_ratio),
            dropout=float(dropout),
            act=str(act),
            out_dim=int(out_dim),
            geotype=str(geotype),
            shapelist=shapelist,
            unified_pos=bool(unified_pos),
            ref=int(ref),
            checkpoint=bool(checkpoint),
        )
        self.backbone = official(args)
        self.model_name = "transolver"
        self.residual = bool(residual)
        self.state_dim = int(out_dim)
        self.mesh_shape = mesh_shape
        self.geotype = str(geotype)

    def forward(
        self,
        query_xyz: torch.Tensor,
        features: torch.Tensor,
        **_ignored,
    ) -> torch.Tensor:
        """``query_xyz`` [B,N,3] or [N,3]; ``features`` [B,N,C] or [N,C]."""
        squeeze = query_xyz.ndim == 2
        xyz = query_xyz.unsqueeze(0) if squeeze else query_xyz
        fx = features.unsqueeze(0) if squeeze else features
        previous = fx[..., : self.state_dim]
        delta = self.backbone(xyz.contiguous(), fx.contiguous())
        prediction = previous + delta if self.residual else delta
        return prediction[0] if squeeze else prediction


def build_official_transolver(**overrides) -> nn.Module:
    """Paper-faithful Transolver with our feature width (16 in, 4 out)."""
    kwargs = {
        "fun_dim": 16,
        "space_dim": 3,
        "out_dim": 4,
        "n_hidden": 128,
        "n_layers": 8,
        "n_heads": 8,
        "slice_num": 64,
        "mlp_ratio": 4,
        "dropout": 0.0,
        "geotype": "unstructured",
    }
    kwargs.update(overrides)
    return TransolverWaterLily(**kwargs)
