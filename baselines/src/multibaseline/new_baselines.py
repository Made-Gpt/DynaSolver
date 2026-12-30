"""Adapters for newly added official baseline backbones.

The vendor implementations are imported without modification.  These
adapters only package the canonical WaterLily transition tensors and map the
native outputs to the four CFD state channels.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor"


def _prepend(path: Path) -> None:
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


def build_linearno(
    *, input_dim: int = 9, output_dim: int = 4, n_hidden: int = 256,
    n_layers: int = 8, n_heads: int = 8, slice_num: int = 32,
) -> nn.Module:
    """Build the official LinearNO with only contract dimensions changed."""
    model_dir = VENDOR / "linearno" / "AirfRANS" / "models"
    _prepend(model_dir)
    module = importlib.import_module("LinearAttnNeuralOperator")
    return module.LinearAttentionNeuralOperator(
        space_dim=0,
        n_layers=n_layers,
        n_hidden=n_hidden,
        n_head=n_heads,
        mlp_ratio=2,
        fun_dim=input_dim,
        out_dim=output_dim,
        slice_num=slice_num,
        unified_pos=False,
        linear=True,
    )


def build_mspt(
    *, input_dim: int = 9, output_dim: int = 4, n_hidden: int = 256,
    n_layers: int = 5, n_heads: int = 8, supernodes: int = 32,
) -> nn.Module:
    """Build the official unstructured MSPT backbone."""
    _prepend(VENDOR / "mspt")
    _prepend(VENDOR / "mspt" / "benchmarks" / "Neural-Solver-Library-MSPT")
    module = importlib.import_module("MSPT")
    return module.MSPTUnstructured(
        pos_dim=3,
        fx_dim=input_dim,
        out_dim=output_dim,
        num_blocks=n_layers,
        n_hidden=n_hidden,
        num_heads=n_heads,
        V=supernodes,
        Q=1,
        chunking_mode="linear",
        unified_pos=False,
        Time_Input=False,
    )


def build_abupt(
    *, output_dim_surface: int = 4, output_dim_volume: int = 4,
    dim: int = 192, geometry_depth: int = 1, num_heads: int = 3,
    num_surface_blocks: int = 6, num_volume_blocks: int = 6,
    radius: float = 0.25,
) -> nn.Module:
    """Build the official AB-UPT model with a four-channel volume head."""
    _prepend(VENDOR / "ab-upt" / "src")
    module = importlib.import_module("model")
    return module.AnchoredBranchedUPT(
        ndim=3,
        input_dim=3,
        output_dim_surface=output_dim_surface,
        output_dim_volume=output_dim_volume,
        dim=dim,
        geometry_depth=geometry_depth,
        num_heads=num_heads,
        num_surface_blocks=num_surface_blocks,
        num_volume_blocks=num_volume_blocks,
        radius=radius,
    )


class LinearNOTransitionAdapter(nn.Module):
    """Package point features for the official LinearNO implementation."""

    def __init__(self, backbone: nn.Module, input_dim: int = 9) -> None:
        super().__init__()
        self.backbone = backbone
        self.input_projection = nn.Identity()
        self.input_dim = input_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(f"LinearNO expects [B,N,{self.input_dim}], got {tuple(features.shape)}")
        return self.backbone(_as_data(features))


class MSPTTransitionAdapter(nn.Module):
    """Package WaterLily coordinates/features for official MSPT."""

    def __init__(self, backbone: nn.Module, feature_dim: int = 9) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim

    def forward(self, xyz: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"MSPT expects xyz [B,N,3], got {tuple(xyz.shape)}")
        if features.shape[:2] != xyz.shape[:2] or features.shape[-1] != self.feature_dim:
            raise ValueError(f"MSPT expects features [B,N,{self.feature_dim}], got {tuple(features.shape)}")
        return self.backbone(xyz, features)


class ABUPTTransitionAdapter(nn.Module):
    """Call the official AB-UPT geometry/anchor/query interface."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        geometry_position: torch.Tensor,
        geometry_supernode_idx: torch.Tensor,
        surface_anchor_position: torch.Tensor,
        volume_anchor_position: torch.Tensor,
        *,
        surface_query_position: torch.Tensor | None = None,
        volume_query_position: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.backbone(
            geometry_position=geometry_position,
            geometry_supernode_idx=geometry_supernode_idx,
            geometry_batch_idx=None,
            surface_anchor_position=surface_anchor_position,
            volume_anchor_position=volume_anchor_position,
            surface_query_position=surface_query_position,
            volume_query_position=volume_query_position,
        )


def _as_data(features: torch.Tensor) -> Any:
    """Create the small PyG-like object expected by the vendor LinearNO."""
    class Data:
        pass

    data = Data()
    # Keep the batch dim: the vendor forward understands [N, C] (single cloud)
    # and [B, N, C] (batched) - see the patch note in the vendored file.
    data.x = features[0] if features.shape[0] == 1 else features
    return data
