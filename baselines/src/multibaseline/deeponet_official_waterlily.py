"""Official RealPDEBench 3-D CNN DeepONet wired to the WaterLily persistent contract.

Upstream: ``vendor/realpdebench/realpdebench/model/deeponet.py`` (the official
reference implementation this project already vendors).  Faithful bits:

* branch = the vendor 3-D CNN over the input **field** (``[B,T,H,W,C]``); the
  ``AdaptiveAvgPool3d((1,4,4))`` head makes it shape agnostic, so our
  ``(18,18,36)`` lattice needs **no padding**;
* trunk = the vendor coordinate MLP evaluated on its internal ``[0,1]^3`` index
  grid (the model never sees physical metres — that is upstream behaviour);
* fusion = the vendor ``output_net(branch * trunk)`` (the "unstacked" form);
* output = the **absolute** next frame, not a residual.

Our only adaptation is the plumbing: the flat 11664-point batch is reshaped to
the vendor grid and the vendor grid is flattened back.  The point order matches
the packer (``(x, y, z)`` with ``x`` slowest), and that is asserted on the first
forward using ``static_fx[0:3]``, which carries the normalised query coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, QUERY_SLICE, assert_lattice_axis_order
from .official_backends import build_official_deeponet

#: channels 0:4 of the query-family feature vector
STATE_CHANNELS = 4


class WaterLilyOfficialDeepONet(nn.Module):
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


def build_official_deeponet_waterlily(**overrides) -> nn.Module:
    """RealPDEBench DeepONet sized for our 18x18x36 lattice."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "p": 128,
        "dropout_rate": 0.1,
    }
    kwargs.update(overrides)
    return WaterLilyOfficialDeepONet(**kwargs)
