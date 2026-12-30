from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn

from .grid import VoxelMapper


def _load_vendor_dpot() -> type[nn.Module]:
    source = Path(__file__).resolve().parents[2] / "vendor" / "dpot" / "models" / "dpot3d.py"
    spec = importlib.util.spec_from_file_location("multibaseline_vendor_dpot3d", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load vendored DPOT source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DPOTNet3D


class PointDPOT3DAdapter(nn.Module):
    """Use the vendored DPOT 3D model behind a fixed point-bank bridge.

    DPOT itself is a regular-grid operator. The wrapper is therefore a
    compatibility adapter only; a G1 result is gated by the point/grid
    reconstruction audit and must not be reported when that gate fails.
    """

    name = "dpot3d_grid_adapter"

    def __init__(
        self,
        mapper: VoxelMapper,
        *,
        static_dim: int = 11,
        boundary_dim: int = 8,
        width: int = 64,
        patch_size: int = 4,
        depth: int = 2,
        blocks: int = 4,
        modes: int = 8,
    ) -> None:
        super().__init__()
        if mapper.resolution % patch_size:
            raise ValueError("mapper resolution must be divisible by patch_size")
        dpot_net = _load_vendor_dpot()
        self.mapper = mapper
        self.point_input_dim = 4 + static_dim + boundary_dim
        self.grid_model = dpot_net(
            img_size=mapper.resolution,
            patch_size=patch_size,
            in_channels=self.point_input_dim,
            out_channels=4,
            in_timesteps=1,
            out_timesteps=1,
            n_blocks=blocks,
            embed_dim=width,
            depth=depth,
            modes=modes,
            mlp_ratio=1.0,
            normalize=False,
        )

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        del query_xyz
        point_input = torch.cat((previous_state, static_fx, boundary_feat), dim=-1)
        grid = self.mapper.point_to_voxel(point_input)
        grid_sequence = grid.permute(0, 2, 3, 4, 1).unsqueeze(-2).contiguous()
        prediction = self.grid_model(grid_sequence)[..., 0, :]
        return self.mapper.voxel_to_point(prediction.permute(0, 4, 1, 2, 3).contiguous())
