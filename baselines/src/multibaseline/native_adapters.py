"""Thin wrappers that call native baseline backbones without changing them.

These wrappers are deliberately dependency-light. A vendor model instance is
passed in by its own launcher, so importing this module never changes vendor
code or silently substitutes a local reimplementation.
"""

from __future__ import annotations

import torch
from torch import nn

from .rich_adapters import (
    DeepONetInput,
    OfficialDeepONetInput,
    FourChannelOutputAdapter,
    GraphInput,
    GridInput,
    NativeGraphAdapter,
    NativeGridAdapter,
    NativePointAdapter,
    PhysGTOInput,
    validate_four_channel_prediction,
)


class DeepONetBackboneAdapter(nn.Module):
    """Call a native DeepONet branch/trunk backbone and normalize its output."""

    def __init__(self, backbone: nn.Module, *, hidden_dim: int, output_is_delta: bool = True) -> None:
        super().__init__()
        self.backbone = backbone
        self.output = FourChannelOutputAdapter(hidden_dim, residual=output_is_delta)

    def forward(self, value: DeepONetInput) -> torch.Tensor:
        hidden = self.backbone(value.branch_features, value.trunk_features)
        if hidden.shape[-1] == 4:
            prediction = value.previous_state + hidden if self.output.residual else hidden
        else:
            prediction = self.output(hidden, value.previous_state)
        validate_four_channel_prediction(prediction, value.target_state)
        return prediction


class OfficialDeepONetBackboneAdapter(nn.Module):
    """Call the vendor RealPDEBench 3-D CNN DeepONet."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, value: OfficialDeepONetInput) -> torch.Tensor:
        # Vendor DeepONet expects [B,T,H,W,C] and internally permutes to the
        # Conv3d layout. Its output is [B,T,H,W,4].
        prediction = self.backbone(value.branch_grid.unsqueeze(0))
        target = value.target_state.unsqueeze(0)
        validate_four_channel_prediction(prediction, target)
        return prediction


class OfficialUnet3DBackboneAdapter(nn.Module):
    """Call the vendor RealPDEBench Unet3d grid model."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, value: GridInput) -> torch.Tensor:
        if value.features.shape != (9, 32, 32, 32):
            raise ValueError("official Unet3d expects GridInput.features [9,32,32,32]")
        # Vendor Unet3d accepts channel-last [B,F,H,W,C] and performs its
        # own permutation to Conv3d's [B,C,F,H,W] layout.
        source = value.features.permute(1, 2, 3, 0).unsqueeze(0).contiguous()
        result = self.backbone(source)
        if result.ndim != 5 or result.shape[1:4] != (32, 32, 32) or result.shape[-1] != 4:
            raise ValueError(f"Unet3d returned unsupported shape {tuple(result.shape)}")
        prediction = result.permute(0, 4, 1, 2, 3).contiguous()
        validate_four_channel_prediction(prediction, value.target_state.unsqueeze(0))
        return prediction


class PhysGTOBackboneAdapter(nn.Module):
    """Call the official task-2 PhysGTO signature.

    The vendor task-2 model already returns ``(next_state, delta_state)`` and
    therefore owns the residual update. This wrapper only selects next_state.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, value: PhysGTOInput) -> torch.Tensor:
        result = self.backbone(
            value.node_pos,
            value.edges,
            value.t_all,
            value.state_in,
            value.node_type,
        )
        prediction = result[0] if isinstance(result, tuple) else result
        validate_four_channel_prediction(prediction, value.target_state)
        return prediction


class PhysGTOScalarBackboneAdapter(nn.Module):
    """Call the official task-3 PhysGTO signature for scalar fields."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, value: PhysGTOInput) -> torch.Tensor:
        result = self.backbone(value.state_in, value.node_pos, value.edges, value.node_type)
        prediction = result[0] if isinstance(result, tuple) else result
        if prediction.shape[-1] != value.target_state.shape[-1]:
            raise ValueError("task-3 PhysGTO output channels do not match the canonical target")
        return prediction


class GINOBackboneAdapter(nn.Module):
    """Use GINO with the canonical 32^3 volume view.

    GINO's native API is ``(input_geom, latent_queries, output_queries, x=...)``.
    Surface geometry is represented in the volume condition channels (SDF,
    mask and boundary velocity), while output queries remain the canonical
    volume lattice.
    """

    def __init__(
        self,
        backbone: nn.Module,
        latent_queries: torch.Tensor,
        *,
        canonical_input_channels: int = 9,
        native_input_channels: int | None = None,
    ) -> None:
        super().__init__()
        if latent_queries.ndim != 5 or latent_queries.shape[-1] != 3:
            raise ValueError("latent_queries must be [1,D,H,W,3]")
        self.backbone = backbone
        self.input_projection = (
            nn.Identity()
            if native_input_channels is None or native_input_channels == canonical_input_channels
            else nn.Linear(canonical_input_channels, native_input_channels)
        )
        self.register_buffer("latent_queries", latent_queries)

    def forward(self, value: GridInput) -> torch.Tensor:
        xyz = value.xyz.reshape(1, -1, 3)
        output_queries = xyz
        x = value.features.permute(1, 2, 3, 0).reshape(1, -1, value.features.shape[0])
        x = self.input_projection(x)
        prediction = self.backbone(
            input_geom=xyz,
            latent_queries=self.latent_queries,
            output_queries=output_queries,
            x=x,
        )
        if prediction.ndim == 3 and prediction.shape[-1] == 4:
            return prediction
        raise ValueError(f"GINO returned unsupported shape {tuple(prediction.shape)}")


class GAOT3DBackboneAdapter(nn.Module):
    """Build the PyG object expected by the official GAOT-3D model."""

    def __init__(self, backbone: nn.Module, *, native_input_channels: int | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.input_projection = (
            nn.Identity()
            if native_input_channels is None
            else nn.Linear(9, native_input_channels)
        )

    def forward(self, value: GridInput) -> torch.Tensor:
        try:
            from torch_geometric.data import Batch, Data
        except ImportError as error:
            raise RuntimeError("GAOT-3D adapter requires torch-geometric") from error
        pos = value.xyz.reshape(-1, 3)
        features = value.features.permute(1, 2, 3, 0).reshape(-1, value.features.shape[0])
        features = self.input_projection(features)
        if features.shape[-1] < 3:
            raise ValueError("GAOT-3D requires at least 3 feature channels including coordinates")
        # The checked-in DrivAerNet config uses encoder_feature_attr=["pos",
        # "c"]. Coordinates are supplied by pos; c carries the remaining
        # canonical field/geometry channels.
        graph = Data(pos=pos, c=features[..., 3:])
        graph.batch = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
        batch = Batch.from_data_list([graph])
        prediction = self.backbone(batch)
        if prediction.ndim != 2 or prediction.shape[-1] != 4:
            raise ValueError(f"GAOT-3D returned unsupported shape {tuple(prediction.shape)}")
        return prediction.unsqueeze(0)


class DPOTBackboneAdapter(nn.Module):
    """Call the vendor DPOTNet3D ``[B,X,Y,Z,T,C]`` interface."""

    def __init__(self, backbone: nn.Module, *, residual: bool = True) -> None:
        super().__init__()
        self.backbone = backbone
        self.residual = residual

    def forward(self, value: GridInput) -> torch.Tensor:
        if value.features.ndim != 4 or value.features.shape[0] != 9 or value.features.shape[1:] != (32, 32, 32):
            raise ValueError(
                "DPOT adapter expects unbatched GridInput.features [9,32,32,32]"
            )
        if value.previous_state.shape != (4, 32, 32, 32):
            raise ValueError(
                "DPOT adapter expects unbatched previous_state [4,32,32,32]"
            )
        # DPOTNet3D adds four coordinate channels internally and aggregates
        # the explicit time axis, so its input channel count is the canonical
        # packed grid channel count and T=1 for one-step rollout.
        source = value.features.permute(1, 2, 3, 0).unsqueeze(0).unsqueeze(4)
        result = self.backbone(source)
        if isinstance(result, tuple):
            result = result[0]
        if result.ndim != 6 or result.shape[1:4] != (32, 32, 32) or result.shape[-1] != 4:
            raise ValueError(f"DPOTNet3D returned unsupported shape {tuple(result.shape)}")
        prediction = result[..., 0, :].permute(0, 4, 1, 2, 3)
        previous = value.previous_state.unsqueeze(0)
        return previous + prediction if self.residual else prediction


def wrap_native_backbone(
    name: str,
    backbone: nn.Module,
    *,
    input_dim: int | None = None,
    hidden_dim: int | None = None,
    latent_queries: torch.Tensor | None = None,
    native_input_dim: int | None = None,
    native_output_dim: int | None = None,
    residual: bool = True,
) -> nn.Module:
    """Select a thin wrapper for a vendor backbone instance.

    Model construction, official configuration, and checkpoint loading remain
    outside this function so that adapters cannot accidentally shrink a model.
    """
    if name in {
        "transolver_v0",
        "v0_fs",
        "v0_gt",
        "v0_pt",
        "galerkin_transformer",
        "gk_transformer",
        "gk_transformer_v2",
        "upt",
        "gaot",
        "mountain_wind_transformer",
    }:
        if input_dim is None or hidden_dim is None:
            raise ValueError(f"{name} point wrapper needs input_dim and hidden_dim")
        return NativePointAdapter(backbone, input_dim=input_dim, hidden_dim=hidden_dim, residual=residual)
    if name in {"mgn", "mgn_knn", "gns", "sdf_gns", "bsms_gnn", "bsms", "mus_gnn"}:
        if input_dim is None or hidden_dim is None:
            raise ValueError(f"{name} graph wrapper needs input_dim and hidden_dim")
        return NativeGraphAdapter(backbone, input_dim=input_dim, hidden_dim=hidden_dim, residual=residual)
    if name in {"deeponet", "deeponet_sensor"}:
        if hidden_dim is None:
            raise ValueError("deeponet wrapper needs hidden_dim")
        return DeepONetBackboneAdapter(backbone, hidden_dim=hidden_dim, output_is_delta=residual)
    if name == "deeponet_official":
        return OfficialDeepONetBackboneAdapter(backbone)
    if name == "unet_official":
        return OfficialUnet3DBackboneAdapter(backbone)
    if name == "physgto":
        return PhysGTOBackboneAdapter(backbone)
    if name == "gino":
        if latent_queries is None:
            raise ValueError("gino wrapper needs latent_queries")
        return GINOBackboneAdapter(
            backbone,
            latent_queries,
            native_input_channels=native_input_dim,
        )
    if name == "gaot3d":
        return GAOT3DBackboneAdapter(backbone, native_input_channels=native_input_dim)
    if name == "dpot":
        return DPOTBackboneAdapter(backbone, residual=residual)
    if name in {"lno", "mamba_neural_operator", "fno", "unet", "cno"}:
        if input_dim is None:
            raise ValueError(f"{name} grid wrapper needs input_dim")
        return NativeGridAdapter(
            backbone,
            input_channels=input_dim,
            native_input_channels=native_input_dim,
            native_output_channels=native_output_dim,
            residual=residual,
        )
    raise ValueError(f"no native wrapper registered for {name}")
