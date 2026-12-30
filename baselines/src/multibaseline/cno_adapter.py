"""RealPDEBench CNO3d on the native RoboCFD-4D lattice."""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_cno3d


class RoboCFDCNO(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "cno"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        N_layers: int = 3,
        residual: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        g0, g1, g2 = (int(v) for v in grid)
        self.grid = (g0, g1, g2)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "cno_res" if self.residual else "cno"
        self.mesh_shape = self.grid
        # The vendor permutes [B,T,H,W,C] -> [B,C,T,H,W] only when C < T; our T is
        # the x axis, so guard the assumption instead of silently mis-reading.
        if self.input_channels >= g0:
            raise ValueError(
                f"CNO3d's auto-permute needs channels < T; got C={self.input_channels} "
                f"and T={g0}"
            )
        self._checked = not bool(check_axis_order)
        self.backbone = build_official_cno3d(
            in_dim=self.input_channels,
            out_dim=self.output_channels,
            in_size=g2,  # load_model.py: in_size = input_shape[2]
            N_layers=int(N_layers),
        )

    def _assert_axis_order(self, features: torch.Tensor) -> None:
        assert_lattice_axis_order(features, self.grid)
        self._checked = True

    def forward(
        self,
        query_xyz: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` is unused (see module doc)."""
        if features is None:
            raise ValueError("RoboCFDCNO needs the query-family feature vector")
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        batch, points, channels = fx.shape
        if channels != self.input_channels:
            raise ValueError(
                f"expected {self.input_channels} feature channels, got {channels}"
            )
        g0, g1, g2 = self.grid
        if points != g0 * g1 * g2:
            raise ValueError(f"expected {g0 * g1 * g2} points, got {points}")
        if not self._checked:
            self._assert_axis_order(fx)

        # Our flatten order (x slowest) *is* the vendor's [B, T, H, W, C].
        lattice = fx.reshape(batch, g0, g1, g2, channels).contiguous()
        prediction = self.backbone(lattice)
        expected = (batch, g0, g1, g2, self.output_channels)
        if tuple(prediction.shape) != expected:
            raise ValueError(
                f"vendor CNO3d returned {tuple(prediction.shape)}, expected {expected}"
            )
        result = prediction.reshape(batch, points, self.output_channels)
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_cno_adapter(**overrides) -> nn.Module:
    """Vendor CNO3d sized for our 52x18x34 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "N_layers": 3,
        "residual": False,
    }
    kwargs.update(overrides)
    return RoboCFDCNO(**kwargs)
