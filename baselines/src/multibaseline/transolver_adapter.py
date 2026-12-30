"""Transolver on the fixed point bank, with a residual four-channel output."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn


class TransolverRoboCFD(nn.Module):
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
        from .transolver_backbone import Model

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
        self.backbone = Model(args)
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
    return TransolverRoboCFD(**kwargs)
