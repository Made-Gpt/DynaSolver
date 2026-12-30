"""NeuralOperator FNO on RoboCFD-4D with the released spectral mode counts."""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_fno3d

#: Retain the mode counts used to train the published FNO weights.
DEFAULT_MODES: tuple[int, int, int] = (9, 9, 18)
#: channels 0:4 of the query-family feature vector
STATE_CHANNELS = 4


class RoboCFDFNO(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "fno"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        n_modes: tuple[int, int, int] = DEFAULT_MODES,
        hidden_channels: int = 64,
        n_layers: int = 4,
        residual: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.n_modes = tuple(int(v) for v in n_modes)
        self.residual = bool(residual)
        self.model_name = "fno_res" if self.residual else "fno"
        self.mesh_shape = self.grid
        self._checked = not bool(check_axis_order)
        self.backbone = build_official_fno3d(
            in_channels=self.input_channels,
            out_channels=self.output_channels,
            n_modes=self.n_modes,
            hidden_channels=int(hidden_channels),
            n_layers=int(n_layers),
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
            raise ValueError("RoboCFDFNO needs the query-family feature vector")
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

        # neuralop's FNO is channels-first: [B, C, X, Y, Z].
        grid_input = fx.reshape(batch, g0, g1, g2, channels).permute(0, 4, 1, 2, 3)
        prediction = self.backbone(grid_input.contiguous())
        if prediction.shape != (batch, self.output_channels, g0, g1, g2):
            raise ValueError(
                f"vendor FNO returned {tuple(prediction.shape)}, expected "
                f"{(batch, self.output_channels, g0, g1, g2)}"
            )
        result = prediction.permute(0, 2, 3, 4, 1).reshape(
            batch, points, self.output_channels
        )
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_fno_adapter(**overrides) -> nn.Module:
    """Vendor FNO sized for our 52x18x34 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "n_modes": DEFAULT_MODES,
        "hidden_channels": 64,
        "n_layers": 4,
        "residual": False,
    }
    kwargs.update(overrides)
    return RoboCFDFNO(**kwargs)
