"""Official RealPDEBench ``MWT3d`` (multiwavelet transformer) on our lattice.

Upstream: ``vendor/realpdebench`` -- the same checkout that supplies our DeepONet
and U-Net -- reached through ``official_backends.build_official_mwt3d``.  The
multiwavelet operator is a genuinely different family from the Fourier /
attention / graph arms already in the table (wavelet decomposition + per-level
transforms), which is why it is worth a row.

Layout, taken from the vendor's own loader: tensors are ``[T, H, W, C]`` with
channels last, and ``MWT3d(shape_in=input.shape, shape_out=target.shape)``.  Its
multiwavelet block splits the first two axes by even/odd strides for
``floor(log2(Nx))`` levels, so **both axes must be powers of two**.

Adaptation, and the only adaptation:

* our flat ``[B, N, C]`` bank is reshaped to ``[B, X, Y, Z, C]`` and read as
  ``(T, H, W) = (Z, X, Y)`` -- the wavelet runs on the horizontal ``(X, Y)``
  slab and ``Z`` is the untouched third axis (the vendor requires
  ``alpha <= T/2``; with ``T = 36`` and ``alpha = 5`` that holds);
* ``X`` and ``Y`` (18) are zero-padded to 32 so the decomposition is exact, and
  cropped back afterwards, so the loss stays on the 11664 real lattice points;
* the flatten order is asserted once (``multibaseline.lattice``).

Output is the **absolute** next field, matching that of the other grid arms;
``residual=True`` is the documented ablation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_mwt3d

#: The multiwavelet decomposition halves both transformed axes per level, so they
#: are padded to the next power of two above 18.
DEFAULT_PAD_TO = 32


def _next_pow2(value: int) -> int:
    value = max(int(value), 1)
    return 1 << (value - 1).bit_length()
#: configs/controlled_cylinder/mwt.yaml
DEFAULT_HYPERPARAMS = dict(k=3, alpha=5, c=4, nCZ=4, L=0, base="legendre")


class WaterLilyMWT(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "mwt"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        pad_to: int = DEFAULT_PAD_TO,
        residual: bool = False,
        check_axis_order: bool = True,
        **hyperparams,
    ) -> None:
        super().__init__()
        g0, g1, g2 = (int(v) for v in grid)
        self.grid = (g0, g1, g2)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "mwt_res" if self.residual else "mwt"
        self.mesh_shape = self.grid

        # The vendor decomposes both transformed axes jointly with
        # ns = floor(log2(Nx)) levels, so they must be the *same* power of
        # two: pad X and Y to max(next_pow2(X), next_pow2(Y)).
        padded = max(int(pad_to), _next_pow2(g0), _next_pow2(g1))
        self.padded_h = padded
        self.padded_w = padded
        for size, tag in ((self.padded_h, "X/H"), (self.padded_w, "Y/W")):
            if size & (size - 1):
                raise ValueError(
                    f"the multiwavelet transform needs the transformed axes to be "
                    f"powers of two; {tag} padded size is {size}"
                )
        self.pad_h, self.pad_w = self.padded_h - g0, self.padded_w - g1

        self._checked = not bool(check_axis_order)
        settings = dict(DEFAULT_HYPERPARAMS)
        settings.update(hyperparams)
        if settings["alpha"] > g2 / 2:
            raise ValueError(
                f"the vendor requires alpha <= T/2; alpha={settings['alpha']} "
                f"but the untouched axis is {g2}"
            )
        self.backbone = build_official_mwt3d(
            shape_in=(g2, self.padded_h, self.padded_w, self.input_channels),
            shape_out=(g2, self.padded_h, self.padded_w, self.output_channels),
            **settings,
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
            raise ValueError("WaterLilyMWT needs the query-family feature vector")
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

        # [B, N, C] -> [B, X, Y, Z, C] -> vendor's (T, H, W, C) = (Z, X, Y, C).
        lattice = fx.reshape(batch, g0, g1, g2, channels).permute(0, 3, 1, 2, 4)
        if self.pad_h or self.pad_w:
            # F.pad counts from the right: (C, W, H, T).
            lattice = F.pad(
                lattice,
                (0, 0, self.pad_w // 2, self.pad_w - self.pad_w // 2,
                 self.pad_h // 2, self.pad_h - self.pad_h // 2, 0, 0),
            )
        prediction = self.backbone(lattice.contiguous())
        expected = (
            batch, g2, self.padded_h, self.padded_w, self.output_channels
        )
        if tuple(prediction.shape) != expected:
            raise ValueError(
                f"vendor MWT3d returned {tuple(prediction.shape)}, expected {expected}"
            )
        if self.pad_h or self.pad_w:
            lo_h, lo_w = self.pad_h // 2, self.pad_w // 2
            prediction = prediction[:, :, lo_h : lo_h + g0, lo_w : lo_w + g1, :]
        result = prediction.permute(0, 2, 3, 1, 4).reshape(
            batch, points, self.output_channels
        )
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_mwt_waterlily(**overrides) -> nn.Module:
    """Vendor MWT3d sized for our 18x18x36 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "pad_to": DEFAULT_PAD_TO,
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyMWT(**kwargs)
