"""Input/output adapters shared by all rich-sequence baselines.

The adapters intentionally stop at the native-model boundary. Vendor
backbones remain in ``vendor/`` and are never reimplemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from .rich_sequence import GraphView, GridView, PointView, RichSequenceSample


@dataclass(frozen=True)
class PointInput:
    query_xyz: torch.Tensor
    previous_state: torch.Tensor
    conditioning: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor
    source_index: torch.Tensor


@dataclass(frozen=True)
class GraphInput:
    node_features: torch.Tensor
    node_xyz: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    previous_state: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor
    source_index: torch.Tensor


@dataclass(frozen=True)
class GridInput:
    features: torch.Tensor
    previous_state: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor
    xyz: torch.Tensor


@dataclass(frozen=True)
class DeepONetInput:
    branch_features: torch.Tensor
    trunk_features: torch.Tensor
    previous_state: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor
    source_index: torch.Tensor


@dataclass(frozen=True)
class OfficialDeepONetInput:
    """Input for the vendor RealPDEBench 3-D CNN DeepONet."""

    branch_grid: torch.Tensor
    trunk_xyz: torch.Tensor
    previous_state: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor


@dataclass(frozen=True)
class PhysGTOInput:
    node_pos: torch.Tensor
    state_in: torch.Tensor
    edges: torch.Tensor
    t_all: torch.Tensor
    node_type: torch.Tensor
    target_state: torch.Tensor
    target_mask: torch.Tensor
    source_index: torch.Tensor


def _tensor(value: np.ndarray, device: torch.device | str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value)).to(device=device)


def point_input(sample: RichSequenceSample, time_index: int, device: torch.device | str = "cpu") -> PointInput:
    view = sample.point_view(time_index)
    return PointInput(
        query_xyz=_tensor(view.xyz, device),
        previous_state=_tensor(view.previous_state, device),
        conditioning=_tensor(view.conditioning, device),
        target_state=_tensor(view.target_state, device),
        target_mask=_tensor(view.target_mask, device),
        source_index=_tensor(view.source_index, device),
    )


def graph_input(sample: RichSequenceSample, time_index: int, device: torch.device | str = "cpu") -> GraphInput:
    view = sample.graph_view(time_index)
    return GraphInput(
        node_features=_tensor(view.node_features, device),
        node_xyz=_tensor(view.node_xyz, device),
        edge_index=_tensor(view.edge_index, device).long(),
        edge_features=_tensor(view.edge_features, device),
        previous_state=_tensor(view.previous_state, device),
        target_state=_tensor(view.target_state, device),
        target_mask=_tensor(view.target_mask, device),
        source_index=_tensor(view.source_index, device).long(),
    )


def grid_input(sample: RichSequenceSample, time_index: int, device: torch.device | str = "cpu") -> GridInput:
    view = sample.grid_view(time_index)
    # Canonical layout is [D,H,W,C]; PyTorch grid backbones usually consume
    # [B,C,D,H,W]. The batch dimension is added by the model launcher.
    features = torch.from_numpy(np.moveaxis(view.input, -1, 0).copy()).to(device=device)
    previous = torch.from_numpy(np.moveaxis(view.previous_state, -1, 0).copy()).to(device=device)
    target = torch.from_numpy(np.moveaxis(view.target_state, -1, 0).copy()).to(device=device)
    mask = torch.from_numpy(np.moveaxis(view.target_mask, -1, 0).copy()).to(device=device)
    xyz = _tensor(view.xyz, device)
    return GridInput(features, previous, target, mask, xyz)


def deeponet_input(sample: RichSequenceSample, time_index: int, device: torch.device | str = "cpu") -> DeepONetInput:
    view = sample.point_view(time_index)
    # Branch sees the complete current sequence state. Trunk sees the query
    # location and dynamic geometry at the same time index.
    branch = np.concatenate((view.previous_state, view.conditioning), axis=-1)
    trunk = np.concatenate((view.xyz, view.conditioning), axis=-1)
    return DeepONetInput(
        branch_features=_tensor(branch, device),
        trunk_features=_tensor(trunk, device),
        previous_state=_tensor(view.previous_state, device),
        target_state=_tensor(view.target_state, device),
        target_mask=_tensor(view.target_mask, device),
        source_index=_tensor(view.source_index, device).long(),
    )


def official_deeponet_input(
    sample: RichSequenceSample,
    time_index: int,
    device: torch.device | str = "cpu",
) -> OfficialDeepONetInput:
    """Pack the canonical volume into the vendor DeepONet grid contract."""
    view = sample.grid_view(time_index)
    return OfficialDeepONetInput(
        branch_grid=_tensor(view.input, device),
        trunk_xyz=_tensor(view.xyz, device),
        previous_state=_tensor(view.previous_state, device),
        target_state=_tensor(view.target_state, device),
        target_mask=_tensor(view.target_mask, device),
    )


def physgto_input(sample: RichSequenceSample, time_index: int, device: torch.device | str = "cpu") -> PhysGTOInput:
    view = sample.point_view(time_index)
    if sample.edge_index is None:
        raise ValueError("PhysGTO requires canonical edge_index from the data generator")
    # PhysGTO task-2's official encoder expects seven node-condition values:
    # SDF, valid mask, fluid mask, boundary velocity (3), and point type.
    # target_mask is retained as supervision metadata, not duplicated into
    # node_type: target validity is already represented by the t+1 condition.
    if view.conditioning.shape[-1] != 7:
        raise ValueError(f"PhysGTO requires 7 condition channels, got {view.conditioning.shape[-1]}")
    node_type = view.conditioning.astype(np.float32, copy=False)
    edges = np.asarray(sample.edge_index, dtype=np.int64).T
    return PhysGTOInput(
        node_pos=_tensor(view.xyz[None], device),
        state_in=_tensor(view.previous_state[None], device),
        edges=_tensor(edges[None], device).long(),
        t_all=torch.tensor([[float(time_index)]], dtype=torch.float32, device=device),
        node_type=_tensor(node_type[None], device),
        target_state=_tensor(view.target_state[None], device),
        target_mask=_tensor(view.target_mask[None], device),
        source_index=_tensor(view.source_index[None], device).long(),
    )


class FourChannelOutputAdapter(nn.Module):
    """Map native hidden features to the common 4-channel state.

    This is the only trainable module added after a native backbone. It can
    optionally form a residual update from the previous state.
    """

    def __init__(self, hidden_dim: int, *, residual: bool = True) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.projection = nn.Linear(hidden_dim, 4)
        self.residual = residual

    def forward(self, hidden: torch.Tensor, previous_state: torch.Tensor) -> torch.Tensor:
        if hidden.shape[:-1] != previous_state.shape[:-1]:
            raise ValueError("hidden and previous_state point dimensions differ")
        output = self.projection(hidden)
        return previous_state + output if self.residual else output


class NativePointAdapter(nn.Module):
    """Feature projection around a point/token backbone.

    ``backbone`` must accept ``[B,N,width]`` and return the same shape. Its
    depth and parameters are untouched.
    """

    kind: Literal["point"] = "point"

    def __init__(self, backbone: nn.Module, *, input_dim: int, hidden_dim: int, residual: bool = True) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.backbone = backbone
        self.output = FourChannelOutputAdapter(hidden_dim, residual=residual)

    def forward(self, features: torch.Tensor, previous_state: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(self.input_projection(features))
        return self.output(hidden, previous_state)


class NativeGraphAdapter(nn.Module):
    """Feature/output adapter for an upstream graph backbone.

    The wrapped module receives the exact graph tensors through its documented
    callable signature; this class does not alter message-passing parameters.
    """

    kind: Literal["graph"] = "graph"

    def __init__(self, backbone: nn.Module, *, input_dim: int, hidden_dim: int, residual: bool = True) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.backbone = backbone
        self.output = FourChannelOutputAdapter(hidden_dim, residual=residual)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.backbone(
            self.input_projection(node_features), edge_index, edge_features
        )
        return self.output(hidden, previous_state)


class NativeGridAdapter(nn.Module):
    """Channel adapter for a native [B,C,32,32,32] grid backbone."""

    kind: Literal["grid"] = "grid"

    def __init__(
        self,
        backbone: nn.Module,
        *,
        input_channels: int,
        native_input_channels: int | None = None,
        native_output_channels: int | None = None,
        residual: bool = True,
    ) -> None:
        super().__init__()
        native_input_channels = native_input_channels or input_channels
        native_output_channels = native_output_channels or native_input_channels
        self.input_projection = nn.Conv3d(input_channels, native_input_channels, kernel_size=1)
        self.backbone = backbone
        self.output_projection = nn.Conv3d(native_output_channels, 4, kernel_size=1)
        self.residual = residual

    def forward(self, features: torch.Tensor, previous_state: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(self.input_projection(features))
        output = self.output_projection(hidden)
        return previous_state + output if self.residual else output


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    family: Literal["point", "graph", "grid", "deeponet", "physgto", "blocked"]
    source: str
    requires_official_backend: bool = False


ADAPTER_SPECS = {
    "transolver_v0": AdapterSpec("transolver_v0", "point", "local production/V0"),
    "v0_fs": AdapterSpec("v0_fs", "point", "qianrui DynamicTransolverV0 from_scratch"),
    "v0_gt": AdapterSpec("v0_gt", "point", "qianrui DynamicTransolverV0 GeoPT initialization"),
    "v0_pt": AdapterSpec("v0_pt", "point", "qianrui DynamicTransolverV0 GeoPT initialization"),
    "deeponet": AdapterSpec("deeponet", "deeponet", "local point adapter"),
    "deeponet_official": AdapterSpec("deeponet_official", "deeponet", "vendor/realpdebench"),
    "deeponet_sensor": AdapterSpec("deeponet_sensor", "deeponet", "local point adapter"),
    "galerkin_transformer": AdapterSpec("galerkin_transformer", "point", "vendor/galerkin-transformer"),
    "gk_transformer": AdapterSpec("gk_transformer", "point", "vendor/galerkin-transformer"),
    "gk_transformer_v2": AdapterSpec("gk_transformer_v2", "point", "vendor/galerkin-transformer"),
    "mgn": AdapterSpec("mgn", "graph", "vendor/deepmind meshgraphnets"),
    "mgn_knn": AdapterSpec("mgn_knn", "graph", "qianrui existing local adapter"),
    "gns": AdapterSpec("gns", "graph", "vendor/deepmind learning_to_simulate"),
    "sdf_gns": AdapterSpec("sdf_gns", "graph", "qianrui existing local adapter"),
    "bsms_gnn": AdapterSpec("bsms_gnn", "graph", "vendor/bsms-gnn"),
    "bsms": AdapterSpec("bsms", "graph", "vendor/bsms-gnn"),
    "mus_gnn": AdapterSpec("mus_gnn", "graph", "vendor/graphs4cfd", requires_official_backend=True),
    "physgto": AdapterSpec("physgto", "physgto", "vendor/physgto"),
    "gino": AdapterSpec("gino", "grid", "vendor/neuraloperator"),
    "upt": AdapterSpec("upt", "point", "vendor/upt"),
    "gaot": AdapterSpec("gaot", "point", "vendor/gaot"),
    "gaot3d": AdapterSpec("gaot3d", "grid", "vendor/gaot-3d"),
    "lno": AdapterSpec("lno", "grid", "vendor/laplace-neural-operator"),
    "mamba_neural_operator": AdapterSpec("mamba_neural_operator", "grid", "vendor/mamba-neural-operator"),
    "mountain_wind_transformer": AdapterSpec("mountain_wind_transformer", "point", "vendor/patch-wind-operators"),
    "fno": AdapterSpec("fno", "grid", "vendor/neuraloperator"),
    "unet": AdapterSpec("unet", "grid", "vendor/realpdebench"),
    "unet_official": AdapterSpec("unet_official", "grid", "vendor/realpdebench"),
    "cno": AdapterSpec("cno", "grid", "vendor/cno"),
    "dpot": AdapterSpec("dpot", "grid", "vendor/dpot"),
}


def get_adapter_spec(name: str) -> AdapterSpec:
    try:
        return ADAPTER_SPECS[name]
    except KeyError as error:
        raise ValueError(f"unknown rich-sequence baseline: {name}") from error


def masked_full_node_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(f"prediction {prediction.shape} != target {target.shape}")
    expanded = mask.to(dtype=prediction.dtype)
    if prediction.shape[-1] == 4:
        if expanded.shape == prediction.shape[:-1]:
            expanded = expanded.unsqueeze(-1)
    elif prediction.ndim >= 2 and prediction.shape[1] == 4:
        if expanded.shape == (prediction.shape[0], *prediction.shape[2:]):
            expanded = expanded.unsqueeze(1)
    try:
        torch.broadcast_shapes(expanded.shape, prediction.shape)
    except RuntimeError as error:
        raise ValueError(f"mask {expanded.shape} is not broadcastable to prediction {prediction.shape}") from error
    denominator = expanded.expand_as(prediction).sum().clamp_min(1.0)
    return ((prediction - target).square() * expanded).sum() / denominator


def validate_four_channel_prediction(prediction: torch.Tensor, target: torch.Tensor) -> None:
    channel_last = prediction.ndim >= 1 and prediction.shape[-1] == 4
    channel_first = prediction.ndim >= 2 and prediction.shape[1] == 4
    if prediction.shape != target.shape or not (channel_last or channel_first):
        raise ValueError(f"expected prediction/target [...,4], got {prediction.shape} and {target.shape}")
    if not torch.isfinite(prediction).all():
        raise ValueError("prediction contains non-finite values")


def parameter_count(module: nn.Module) -> dict[str, int]:
    """Return total/trainable parameter counts for adapter audit manifests."""
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def prepare_baseline_input(
    name: str,
    sample: RichSequenceSample,
    time_index: int,
    device: torch.device | str = "cpu",
) -> PointInput | GraphInput | GridInput | DeepONetInput | PhysGTOInput:
    """Create the canonical input object for every registered baseline.

    This dispatch is intentionally model-agnostic. Native model constructors
    remain responsible for their own official width/depth/configuration.
    """
    spec = get_adapter_spec(name)
    if spec.family == "point":
        return point_input(sample, time_index, device)
    if spec.family == "graph":
        return graph_input(sample, time_index, device)
    if spec.family == "grid":
        return grid_input(sample, time_index, device)
    if spec.family == "deeponet":
        if name == "deeponet_official":
            return official_deeponet_input(sample, time_index, device)
        return deeponet_input(sample, time_index, device)
    if spec.family == "physgto":
        return physgto_input(sample, time_index, device)
    raise RuntimeError(f"{name} requires its official upstream backend before input dispatch")
