"""RealPDEBench Unet3d on RoboCFD-4D.

Pad the y and z axes from 18 and 34 to 24 and 36 for group normalization
and downsampling. Crop the output before computing metrics."""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import build_official_unet3d

#: The vendor resamples only the last two axes by ``prod(dim_mults[:-1]) = 4``;
#: our Y axis is 18, so it is zero-padded to 24 and cropped back.
DEFAULT_PAD_TO = int(os.environ.get("MB_UNET_PAD", "24"))
#: configs/controlled_cylinder/unet.yaml
DEFAULT_DIM_MULTS: tuple[int, ...] = (1, 2, 4)


class RoboCFDUnet3d(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "unet"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        pad_to: int = DEFAULT_PAD_TO,
        dim_mults: tuple[int, ...] = DEFAULT_DIM_MULTS,
        residual: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        g0, g1, g2 = (int(v) for v in grid)
        self.grid = (g0, g1, g2)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "unet_res" if self.residual else "unet"
        self.mesh_shape = self.grid

        # The vendor's Downsample is stride-2 on the last two axes and there is
        # one per resolution step except the last, i.e. len(dim_mults) - 1 of
        # them -- the factor is 2**(n-1), NOT prod(dim_mults[:-1]).
        downsample_factor = 2 ** (len(dim_mults) - 1)
        self.padded_y = int(pad_to) if int(pad_to) >= g1 else g1
        if self.padded_y % downsample_factor:
            raise ValueError(
                f"padded_y={self.padded_y} must be divisible by {downsample_factor}"
            )
        # The vendor also stride-2 resamples the z axis; pad it up to the next
        # multiple of the same factor (52x18x34 -> padded_z=36) and crop back.
        self.padded_z = int(math.ceil(g2 / downsample_factor) * downsample_factor)
        self.pad_z_lo = (self.padded_z - g2) // 2
        self.pad_z_hi = (self.padded_z - g2) - self.pad_z_lo
        # ``dim = input_shape[1]`` becomes the GroupNorm's channel count; the
        # vendor's default ``resnet_groups=8`` requires it to be divisible by 8.
        if self.padded_y % 8:
            raise ValueError(
                f"dim (= input_shape[1] = {self.padded_y}) must be divisible by "
                "the vendor's resnet_groups=8; pad to 24 or 32"
            )
        pad_total = self.padded_y - g1
        self.pad_lo = pad_total // 2
        self.pad_hi = pad_total - self.pad_lo
        self.dim = self.padded_y  # load_model.py: dim = input_shape[1]

        self._checked = not bool(check_axis_order)
        self.backbone = build_official_unet3d(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            dim=self.dim,
            dim_mults=tuple(int(m) for m in dim_mults),
            in_time=g0,
            out_time=g0,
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
            raise ValueError("RoboCFDUnet3d needs the query-family feature vector")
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

        # [B, N, C] -> the vendor's [B, t, x, y, channels] = [B, X, Y, Z, C].
        lattice = fx.reshape(batch, g0, g1, g2, channels)
        if self.padded_y != g1 or self.padded_z != g2:
            # F.pad's spec counts dimensions from the right: (c, z, y, t).
            lattice = F.pad(
                lattice,
                (0, 0, self.pad_z_lo, self.pad_z_hi, self.pad_lo, self.pad_hi, 0, 0),
            )
        prediction = self.backbone(lattice)
        expected = (batch, g0, self.padded_y, self.padded_z, self.output_channels)
        if prediction.shape != expected:
            raise ValueError(
                f"vendor Unet3d returned {tuple(prediction.shape)}, expected {expected}"
            )
        if self.padded_y != g1 or self.padded_z != g2:
            prediction = prediction[
                :, :, self.pad_lo : self.pad_lo + g1, self.pad_z_lo : self.pad_z_lo + g2
            ]
        result = prediction.reshape(batch, points, self.output_channels)
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_unet_adapter(**overrides) -> nn.Module:
    """Vendor Unet3d sized for our 52x18x34 lattice (absolute output by default)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "pad_to": DEFAULT_PAD_TO,
        "dim_mults": DEFAULT_DIM_MULTS,
        "residual": False,
    }
    kwargs.update(overrides)
    return RoboCFDUnet3d(**kwargs)
