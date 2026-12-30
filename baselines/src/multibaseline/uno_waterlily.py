"""neuraloperator ``UNO`` -- the U-shaped Neural Operator -- on our lattice.

Why this arm exists: our table shows a plain U-Net (2015) beating every newer
operator on one-step accuracy, which invites "you must be comparing against the
wrong modern architectures".  UNO (Rahman, Ross & Azizzadenesheli, *U-NO: U-shaped
Neural Operators*, ICML 2022) is the operator-learning family's own U-net: a
U-shaped stack of Fourier layers plus horizontal skips, i.e. the modern
architecture with the same inductive bias (multi-scale + locality-friendly skips).
Running it separates "U-Net wins because it is local and multi-scale" from
"U-Net wins because it is old".

Upstream: ``vendor/neuraloperator`` (``neuralop.models.UNO``), the same checkout
that already backs our FNO and GINO arms, so this needs **no new dependency** in
the training environment.  The structural arguments come from the vendor's own
test configuration (see ``official_backends.build_official_uno3d``).

Adaptation, and the only adaptation: the flat ``[B, N, C]`` bank is reshaped to
the ``[B, C, 18, 18, 36]`` lattice and back, with the flatten order asserted once
(``multibaseline.lattice``).  Output is the absolute next field (UNO's native
mapping, like FNO); ``residual=True`` remains available but is not used by the
headline table.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_uno3d


class WaterLilyUNO(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "uno"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        hidden_channels: int = 64,
        n_layers: int = 5,
        residual: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "uno_res" if self.residual else "uno"
        self.mesh_shape = self.grid
        self._checked = not bool(check_axis_order)
        self.backbone = build_official_uno3d(
            in_channels=self.input_channels,
            out_channels=self.output_channels,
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
            raise ValueError("WaterLilyUNO needs the query-family feature vector")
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

        grid_input = fx.reshape(batch, g0, g1, g2, channels).permute(0, 4, 1, 2, 3)
        prediction = self.backbone(grid_input.contiguous())
        expected = (batch, self.output_channels, g0, g1, g2)
        if tuple(prediction.shape) != expected:
            raise ValueError(
                f"vendor UNO returned {tuple(prediction.shape)}, expected {expected}"
            )
        result = prediction.permute(0, 2, 3, 4, 1).reshape(
            batch, points, self.output_channels
        )
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_uno_waterlily(**overrides) -> nn.Module:
    """Vendor UNO sized for our 18x18x36 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "hidden_channels": 64,
        "n_layers": 5,
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyUNO(**kwargs)
