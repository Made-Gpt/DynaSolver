"""Official neuraloperator FNO wired to the WaterLily persistent contract.

Upstream: ``vendor/neuraloperator`` (``neuralop``), the reference implementation
of Li et al., *Fourier Neural Operator for Parametric Partial Differential
Equations* (ICLR 2021), reached through
``official_backends.build_official_fno3d`` -- the vendor's ``FNO_Medium3d``
recipe (width 64, 4 Fourier layers, lifting ratio 2, projection ratio 4,
``use_channel_mlp``, grid positional embedding).  The network itself is
untouched.

Two deliberate choices, both recorded in the run manifest:

1. **Absolute output.**  FNO maps the input function to the output function
   directly, so the faithful adapter predicts the next field and does *not* add
   the ``previous_state + delta`` shortcut.  The residual variant exists as
   ``fno_res`` because the DeepONet comparison showed that this single choice can
   dominate the outcome; it is an ablation, not the main entry.

2. **Modes.**  The vendor recipe keeps 32 modes per axis on a 32^3 grid, i.e.
   the full spectrum.  Our lattice is 18x18x36, whose real-FFT spectrum is
   9x9x18 (the vendor halves the last axis internally for real data), so
   ``n_modes`` defaults to the same full-spectrum convention instead of 32
   (> the resolution).

The only plumbing is the reshape between the flat ``[B, N, C]`` point bank and
the ``[B, C, 18, 18, 36]`` lattice; the flatten order is asserted once (see
``multibaseline.lattice``), so a transposed field cannot slip through silently.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_fno3d

#: Full spectrum of the 18x18x36 lattice (vendor's convention for FNO_Medium3d).
DEFAULT_MODES: tuple[int, int, int] = (9, 9, 18)
#: channels 0:4 of the query-family feature vector
STATE_CHANNELS = 4


class WaterLilyFNO(nn.Module):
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
            raise ValueError("WaterLilyFNO needs the query-family feature vector")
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


def build_official_fno_waterlily(**overrides) -> nn.Module:
    """Vendor FNO sized for our 18x18x36 lattice (absolute output by default)."""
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
    return WaterLilyFNO(**kwargs)
