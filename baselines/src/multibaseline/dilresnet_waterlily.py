"""DilResNet (dilated residual CNN) on the WaterLily lattice.

Provenance.  The turbulence literature's "DilResNet" baseline is

    Stachenfeld, Fielding, Kochkov, Cranmer, Pfaff, Godwin, Cui, Ho, Battaglia
    & Sanchez-Gonzalez, *Learned Coarse Models for Efficient Turbulence
    Simulation*, ICLR 2022 (arXiv:2112.15275, Dec 2021).

APEBench (Koehler et al., NeurIPS 2024 D&B), the standard benchmark for
autoregressive neural PDE emulators, reports this same arm as "Dilated ResNet
(Dil)" and attributes it to Stachenfeld et al.  That is the citation this arm
should carry in our table.  (The block itself is the dilated-residual family of
Yu & Koltun, ICLR 2016 and Yu, Koltun & Funkhouser, CVPR 2017; the Stachenfeld
et al. paper is what makes it a named turbulence baseline.)

Why this arm.  Our table has the plain U-Net winning and every conv-based arm
beating the global-mixing operators.  The open question is therefore *which*
convolutional ingredient matters -- the U-shape's multi-scale encoder/decoder
with skips, or simply locality plus a large receptive field.  A DilResNet is the
clean control: every layer stays at full resolution (no down/upsampling) and the
receptive field is bought with **dilated** convolutions, so it has locality and
residual connections but no scale hierarchy.

Adaptation, stated explicitly because no official release exists:

* the paper's Dil-ResNet operates on 2-D slices; we apply 3-D convolutions to the
  18x18x36 lattice (our contract is a single-frame 3-D field);
* the paper's dilation schedule grows then shrinks; we use the 1-2-4-8 cycle
  repeated three times, ``width=64``, GroupNorm, GELU -- chosen so the parameter
  count (2,687,044) is comparable with the other conv arms in the table;
* all convs are ``same``-padded (padding = dilation), so the arm needs **no**
  lattice padding, unlike U-Net/MWT/P3D.

Output is the absolute next field; ``residual=True`` exists but is not used in
the headline table (no residual/ablation arms are being run).

Reference implementation.  Neither the paper nor DeepMind released code, but the
architecture is public twice over, and this file follows it layer for layer:

* PDEArena's ``pdearena/modules/twod_resnet.py`` (the implementation the
  Stachenfeld et al. authors contributed to), and
* ``pdequinox`` (Koehler et al.), the package whose ``arch.DilatedResNet`` is
  the Dilated ResNet baseline in APEBench -- its docstring says it is "very close
  to publication of Stachenfeld et al. (2021), based on the implementation of
  PDEArena".

Both describe: pointwise lifting -> ``num_blocks`` residual blocks -> pointwise
projection, where each block runs a *chain* of 3-D/n-D convolutions whose dilation
rates grow then shrink (default ``(1, 2, 4, 8, 4, 2, 1)``), GroupNorm before each
convolution, an activation after each convolution, and an identity bypass.  This
file replicates exactly that (see ``_DilatedResBlock``), with two recorded
adaptations:

* 3-D instead of 2-D (the reference default is a 2-D slice model);
* **zero** padding instead of the reference's ``boundary_mode="periodic"``,
  because our domain is wall-bounded (inlet/outlet plus a free surface), not a
  periodic box -- this matches what the U-Net / CNO arms do.  ``boundary="periodic"``
  restores the reference behaviour if a reviewer asks for it.

An earlier revision of this file was a same-padded dilated cycle (1-2-4-8 x3)
with per-block GroupNorm(8) and GELU -- closer to Yu et al.'s DRN than to the
published DilResNet.  It was replaced on 2026-09-23 after the reference above was
located; that run (<= ep3) is discarded.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order

#: One chain of convolutions per block, dilations growing then shrinking.
#: This is pdequinox's ``DilatedResNet`` default and PDEArena's sqrt-spaced
#: schedule; Stachenfeld et al. use the same grow-then-shrink shape.
DEFAULT_DILATIONS = (1, 2, 4, 8, 4, 2, 1)
DEFAULT_BLOCKS = 3
DEFAULT_WIDTH = 64
DEFAULT_KERNEL_SIZE = 3
#: pdequinox's ``DilatedResBlock`` default (``num_groups=1`` == one normalisation
#: group for all channels, i.e. LayerNorm-like over the channel axis).
DEFAULT_NORM_GROUPS = 1
DEFAULT_ACTIVATION = "relu"

ACTIVATIONS = {
    "relu": torch.nn.ReLU,
    "gelu": torch.nn.GELU,
    "silu": torch.nn.SiLU,
}


def _make_activation(name: str) -> nn.Module:
    try:
        return ACTIVATIONS[str(name).lower()]()
    except KeyError as error:  # pragma: no cover - defensive
        raise ValueError(
            f"unknown activation {name!r}; pick one of {sorted(ACTIVATIONS)}"
        ) from error


def _norm(channels: int, groups: int = DEFAULT_NORM_GROUPS) -> nn.Module:
    """GroupNorm exactly as the reference configures it (default: one group)."""
    groups = max(1, min(int(groups), int(channels)))
    while channels % groups:  # reference never hits this; be safe for odd widths
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _pad_conv(
    x: torch.Tensor,
    conv: nn.Module,
    *,
    padding: int,
    boundary: str,
) -> torch.Tensor:
    """``same``-padded convolution; ``boundary`` selects zero vs periodic."""
    if padding <= 0:
        return conv(x)
    if boundary == "periodic":
        # PhysicsConv(boundary_mode="periodic") in the reference
        x = torch.nn.functional.pad(x, (padding,) * 6, mode="circular")
        return conv(x)
    if boundary != "zero":
        raise ValueError(f"unknown boundary {boundary!r}; use 'zero' or 'periodic'")
    x = torch.nn.functional.pad(x, (padding,) * 6)
    return conv(x)


class _DilatedResBlock(nn.Module):
    """Reference block: norm -> conv(dilation) -> activation, repeated, then add.

    Mirrors ``pdequinox.blocks.DilatedResBlock.__call__`` / PDEArena's
    ``DilatedResBlock``:

        x_skip = x
        for norm, conv in zip(norm_layers, conv_layers):
            x = activation(conv(norm(x)))
        return x + bypass(x_skip)

    with ``bypass`` the identity when ``in_channels == out_channels`` (always the
    case inside the stack) and a pointwise convolution otherwise.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dilation_rates: tuple[int, ...] = DEFAULT_DILATIONS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        norm_groups: int = DEFAULT_NORM_GROUPS,
        activation: str = DEFAULT_ACTIVATION,
        boundary: str = "zero",
    ) -> None:
        super().__init__()
        self.dilation_rates = tuple(int(d) for d in dilation_rates)
        self.kernel_size = int(kernel_size)
        self.boundary = boundary

        self.norm_layers = nn.ModuleList(
            [_norm(in_channels, norm_groups)]
            + [_norm(out_channels, norm_groups) for _ in self.dilation_rates[1:]]
        )
        first, *rest = self.dilation_rates
        self.conv_layers = nn.ModuleList(
            [
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    self.kernel_size,
                    dilation=first,
                    bias=True,
                )
            ]
            + [
                nn.Conv3d(
                    out_channels,
                    out_channels,
                    self.kernel_size,
                    dilation=d,
                    bias=True,
                )
                for d in rest
            ]
        )
        self.activation = _make_activation(activation)
        if out_channels != in_channels:
            self.bypass_norm: nn.Module = _norm(in_channels, norm_groups)
            self.bypass_conv: nn.Module = nn.Conv3d(
                in_channels, out_channels, 1, bias=True
            )
        else:
            self.bypass_norm = nn.Identity()
            self.bypass_conv = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.bypass_conv(self.bypass_norm(x))
        h = x
        for norm, conv, dilation in zip(
            self.norm_layers, self.conv_layers, self.dilation_rates
        ):
            h = self.activation(
                _pad_conv(
                    norm(h),
                    conv,
                    padding=dilation * (self.kernel_size - 1) // 2,
                    boundary=self.boundary,
                )
            )
        return h + skip


class _ChannelAdjust(nn.Module):
    """Pointwise (1x1x1) lifting / projection, as in the reference."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class WaterLilyDilResNet(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "dilresnet"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        width: int = DEFAULT_WIDTH,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
        blocks: int = DEFAULT_BLOCKS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        norm_groups: int = DEFAULT_NORM_GROUPS,
        activation: str = DEFAULT_ACTIVATION,
        boundary: str = "zero",
        residual: bool = False,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "dilresnet_res" if self.residual else "dilresnet"
        self.mesh_shape = self.grid
        self.dilations = tuple(int(d) for d in dilations)
        self.blocks = max(int(blocks), 1)
        self.kernel_size = int(kernel_size)
        self.norm_groups = int(norm_groups)
        self.activation = str(activation)
        self.boundary = str(boundary)
        self._checked = not bool(check_axis_order)

        # Reference layout: pointwise lifting -> blocks -> pointwise projection.
        self.lifting = _ChannelAdjust(self.input_channels, int(width))
        self.stack = nn.Sequential(
            *[
                _DilatedResBlock(
                    int(width),
                    int(width),
                    dilation_rates=self.dilations,
                    kernel_size=self.kernel_size,
                    norm_groups=self.norm_groups,
                    activation=self.activation,
                    boundary=self.boundary,
                )
                for _ in range(self.blocks)
            ]
        )
        self.projection = _ChannelAdjust(int(width), self.output_channels)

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
            raise ValueError("WaterLilyDilResNet needs the query-family feature vector")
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

        # every conv is same-padded, so no lattice padding is needed
        lattice = fx.reshape(batch, g0, g1, g2, channels).permute(0, 4, 1, 2, 3)
        hidden = self.stack(self.lifting(lattice.contiguous()))
        prediction = self.projection(hidden)
        result = prediction.permute(0, 2, 3, 4, 1).reshape(
            batch, points, self.output_channels
        )
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_dilresnet_waterlily(**overrides) -> nn.Module:
    """DilResNet sized for our 18x18x36 lattice (absolute output, no padding).

    ``width=64`` with three blocks is ~2.3M parameters, i.e. the same budget the
    arm had before (2.69M) and the same order as U-Net (3.60M) / MWT (2.90M);
    the reference defaults (``width=32``, two blocks) would be ~0.39M here.
    """
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "width": DEFAULT_WIDTH,
        "dilations": DEFAULT_DILATIONS,
        "blocks": DEFAULT_BLOCKS,
        "kernel_size": DEFAULT_KERNEL_SIZE,
        "norm_groups": DEFAULT_NORM_GROUPS,
        "activation": DEFAULT_ACTIVATION,
        # The reference defaults to periodic padding; our domain is wall-bounded
        # (inlet/outlet + free surface), so zeros match the U-Net/CNO arms here.
        "boundary": "zero",
        "residual": False,
    }
    kwargs.update(overrides)
    return WaterLilyDilResNet(**kwargs)
