"""RealPDEBench CNN DeepONet on the native RoboCFD-4D lattice."""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_deeponet

#: channels 0:4 of the query-family feature vector
STATE_CHANNELS = 4


class RoboCFDOfficialDeepONet(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        p: int = 128,
        dropout_rate: float = 0.1,
        device: str = "cuda",
        check_axis_order: bool = True,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.state_channels = STATE_CHANNELS
        self.model_name = "deeponet_official"
        self.mesh_shape = self.grid
        #: ``False`` = the vendor behaviour (absolute next field).
        #: ``True``  = documented ablation: the same official architecture with the
        #: prediction expressed as a residual on the current state.
        self.residual = bool(residual)
        self._checked = not bool(check_axis_order)
        self.backbone = build_official_deeponet(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            p=int(p),
            dropout_rate=float(dropout_rate),
            device=device,
            shape_in=(*self.grid, self.input_channels),
            shape_out=(*self.grid, self.output_channels),
        )

    def _assert_axis_order(self, features: torch.Tensor) -> None:
        """Verify the flat point order equals the (x, y, z) index grid.

        ``features[..., 4:7]`` is ``static_fx[0:3]`` = the normalised query
        coordinates, so reconstructing them with ``meshgrid(indexing="ij")`` and
        comparing is an exact round-trip check on our reshape/flatten order.
        """
        assert_lattice_axis_order(features, self.grid)
        self._checked = True

    def forward(
        self,
        query_xyz: torch.Tensor | None,
        features: torch.Tensor,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` is unused (see module doc).

        The caller always hands over the full query-family vector (16 channels);
        the state-only ablation slices internally *after* the axis-order check,
        which needs ``static_fx[0:3]``.
        """
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        batch, points, channels = fx.shape
        if channels < self.input_channels:
            raise ValueError(
                f"expected at least {self.input_channels} feature channels, got {channels}"
            )
        g0, g1, g2 = self.grid
        if points != g0 * g1 * g2:
            raise ValueError(f"expected {g0 * g1 * g2} points, got {points}")
        if not self._checked:
            self._assert_axis_order(fx)

        if channels > self.input_channels:
            fx = fx[..., : self.input_channels]
        grid = fx.reshape(batch, g0, g1, g2, self.input_channels).contiguous()
        prediction = self.backbone(grid)
        if prediction.shape != (batch, g0, g1, g2, self.output_channels):
            raise ValueError(
                f"vendor DeepONet returned {tuple(prediction.shape)}, expected "
                f"{(batch, g0, g1, g2, self.output_channels)}"
            )
        result = prediction.reshape(batch, points, self.output_channels)
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_deeponet_adapter(**overrides) -> nn.Module:
    """RealPDEBench DeepONet sized for our 52x18x34 lattice."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "p": 128,
        "dropout_rate": 0.1,
    }
    kwargs.update(overrides)
    return RoboCFDOfficialDeepONet(**kwargs)
