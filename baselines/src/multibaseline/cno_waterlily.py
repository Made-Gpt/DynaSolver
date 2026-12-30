"""Official RealPDEBench ``CNO3d`` (Convolutional Neural Operator) on our lattice.

Why this arm exists: our U-Net beats every newer operator on one-step accuracy.
CNO (Rusch et al., *Convolutional Neural Operators for robust and accurate
learning of PDEs*, 2023) is a *recent* architecture built from convolutions with
filtered non-linearities, encoder/decoder resolution changes and skips -- i.e.
another U-Net-shaped, locality-respecting operator, but from the operator-learning
literature rather than vision.  Together with UNO (ICML 2022) and P3D (ICLR 2026)
it lets the paper argue "it is the inductive bias, not the age of U-Net".

Upstream: ``vendor/realpdebench`` (the checkout that already backs our DeepONet,
U-Net and MWT arms), ``official_backends.build_official_cno3d``, with the
published ``configs/controlled_cylinder/cno.yaml`` hyper-parameters.  Needs **no
new dependency** -- only torch plus the vendored sources.

Layout: the vendor expects ``[B, T, H, W, C]`` and permutes internally to
``[B, C, T, H, W]`` when ``C < T``.  Our flat bank already flattens as
``(x, y, z, c)`` with ``x`` slowest, so it *is* ``[B, T, H, W, C]`` with
``(T, H, W) = (x, y, z)`` -- no reshape gymnastics and **no padding** (verified:
``[1,18,18,36,16] -> (1,18,18,36,4)``).  The only guard is that the auto-permute
heuristic needs ``C < T``; we assert it so a future wider input cannot be
silently mis-read.

Output is the absolute next field; ``residual=True`` stays available but is not
part of the headline table.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_cno3d


class WaterLilyCNO(nn.Module):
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
            raise ValueError("WaterLilyCNO needs the query-family feature vector")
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


def build_official_cno_waterlily(**overrides) -> nn.Module:
    """Vendor CNO3d sized for our 18x18x36 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "N_layers": 3,
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyCNO(**kwargs)
