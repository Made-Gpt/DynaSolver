"""Official P3D (tum-pbs/P3D, ICLR 2026) wired to the WaterLily persistent contract.

Upstream: ``vendor/p3d`` -- Holzschuh, Kohl, Redinger & Thuerey, *P3D: Highly
Scalable 3D Neural Surrogates for Physics Simulations with Global Context*
(`arXiv:2509.10186 <https://arxiv.org/abs/2509.10186>`_, MIT licence).  The
package is imported from the vendored source tree because the PyPI release
``p3d-surrogate`` declares ``requires-python >= 3.12`` while this project runs on
3.11; the sources themselves contain no 3.12-only syntax.

Official instantiation (their README):

    from p3d_surrogate import P3D_S
    model = P3D_S(channel_size=4, channel_size_out=4)
    prediction = model(x).sample          # x: (batch, channels, depth, height, width)

so the network is used exactly as published: channels-first 3-D grid in, an
``Output3D`` with a ``.sample`` field out, single forward pass.  P3D is *also*
trainable as a diffusion model, but the published backbone is a deterministic
field-to-field map when fed the clean field (no timestep / class label / PDE
parameter is passed, which the wrapper defaults to zero).

Adaptation, and the only adaptation:

* the flat ``[B, N, C]`` bank is reshaped to ``[B, C, X, Y, Z]``; the flatten
  order is asserted once (``multibaseline.lattice``);
* ``P3D_S`` mixes two stride-2 downsampling levels with window attention of size
  4, and the vendor's own size bookkeeping then requires **every spatial axis to be
  divisible by 16** -- verified empirically: 16/32/48/64 pass, 24 and 36 fail, and
  non-cubic shapes such as 32x32x48 pass.  Our 18x18x36 lattice is therefore
  zero-padded per axis to the next multiple of 16 -- (32, 32, 48) -- and cropped
  back afterwards, so the loss still covers exactly the 11664 real lattice points.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lattice import DEFAULT_GRID, assert_lattice_axis_order

VENDOR_SRC = Path(__file__).resolve().parents[2] / "vendor" / "p3d" / "src"
#: ``P3D_S``: window attention 4 over two downsampling levels -> axes must be /16.
DEFAULT_PAD_MULTIPLE = 16
_VARIANTS = ("S", "B", "L")


def _load_vendor_p3d():
    """Import ``p3d_surrogate`` from the vendored source tree (not PyPI)."""
    root = str(VENDOR_SRC)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from p3d_surrogate import P3D_B, P3D_L, P3D_S
    except ModuleNotFoundError as error:  # pragma: no cover - env dependent
        raise ImportError(
            "P3D needs its official dependencies (notably `diffusers` and `timm`): "
            f"{error.name}.  Install them in the training environment."
        ) from error
    return {"S": P3D_S, "B": P3D_B, "L": P3D_L}


class WaterLilyP3D(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "p3d"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        pad_multiple: int = DEFAULT_PAD_MULTIPLE,
        variant: str = "S",
        residual: bool = False,
        periodic: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        g0, g1, g2 = (int(v) for v in grid)
        self.grid = (g0, g1, g2)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        variant = str(variant).upper()
        if variant not in _VARIANTS:
            raise ValueError(f"variant must be one of {_VARIANTS}, got {variant!r}")
        self.variant = variant
        self.model_name = "p3d_res" if self.residual else "p3d"
        self.mesh_shape = self.grid

        # Two stride-2 downsampling levels, so all three axes need /4.
        self.pad_multiple = max(int(pad_multiple), 1)
        self.padded = tuple(
            -(-int(v) // self.pad_multiple) * self.pad_multiple for v in self.grid
        )
        self.pad_x, self.pad_y, self.pad_z = (
            p - v for p, v in zip(self.padded, self.grid)
        )

        self._checked = not bool(check_axis_order)
        factories = _load_vendor_p3d()
        self.backbone = factories[variant](
            channel_size=self.input_channels,
            channel_size_out=self.output_channels,
            periodic=bool(periodic),
            partition_size=1,  # the paper's patch/region mode is for 512^3-scale runs
        )

    def _assert_axis_order(self, features: torch.Tensor) -> None:
        assert_lattice_axis_order(features, self.grid)
        self._checked = True

    @staticmethod
    def _pad_sym(x: torch.Tensor, dims: tuple[int, int, int]) -> torch.Tensor:
        pads = (0, 0, 0, 0, 0, 0)  # counted from the right: Z, Y, X, batch
        for axis, extra in enumerate(dims):
            if extra <= 0:
                continue
            lo = extra // 2
            hi = extra - lo
            # F.pad spec is (last, second-last, ...); axis is 2 + index in [X,Y,Z].
            pos = (2 - axis) * 2
            pads = list(pads)
            pads[pos], pads[pos + 1] = lo, hi
        return F.pad(x, tuple(pads))

    def forward(
        self,
        query_xyz: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` is unused (see module doc)."""
        if features is None:
            raise ValueError("WaterLilyP3D needs the query-family feature vector")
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

        # (batch, channels, depth, height, width) -- channels first, like the README.
        grid_input = fx.reshape(batch, g0, g1, g2, channels).permute(0, 4, 1, 2, 3)
        if self.pad_x or self.pad_y or self.pad_z:
            grid_input = self._pad_sym(
                grid_input, (self.pad_x, self.pad_y, self.pad_z)
            )
        output = self.backbone(grid_input)
        prediction = getattr(output, "sample", None)
        if prediction is None:
            prediction = output
        expected = (batch, self.output_channels, *self.padded)
        if tuple(prediction.shape) != expected:
            raise ValueError(
                f"vendor P3D returned {tuple(prediction.shape)}, expected {expected}"
            )
        if self.pad_x or self.pad_y or self.pad_z:
            lo = [p // 2 for p in (self.pad_x, self.pad_y, self.pad_z)]
            prediction = prediction[
                :, :, lo[0] : lo[0] + g0, lo[1] : lo[1] + g1, lo[2] : lo[2] + g2
            ]
        result = prediction.permute(0, 2, 3, 4, 1).reshape(
            batch, points, self.output_channels
        )
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_p3d_waterlily(**overrides) -> nn.Module:
    """Vendor P3D sized for our 18x18x36 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "pad_multiple": DEFAULT_PAD_MULTIPLE,
        "variant": "S",
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyP3D(**kwargs)
