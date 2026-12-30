"""DPOT (ICML 2024) wired to the WaterLily persistent contract.

Upstream: ``thu-ml/DPOT`` (vendored at ``vendor/dpot``).  The paper's selling
point is *large-scale pretraining then finetuning*: official weights live at
https://huggingface.co/hzk17/DPOT (5 sizes, 7M -> 1B).  Training from scratch is
possible but is a weaker baseline than the paper reports, so any run started
without those weights must say so in the report.

Contract mapping (all of it is recorded in the run manifest):

* our per-frame state lives on a **regular 18x18x36 lattice** (11664 cell
  centres), so the flat point set is reshaped back to a grid tensor.  No
  point-cloud -> voxel projection is involved, which is what the older
  "projection gate" objection was about.
* ``DPOTNet3D`` hard-codes a **cubic** ``img_size``/``patch_size``, so the
  18x18x36 field is right-padded to 36x36x36 and an extra "real cell" mask
  channel is appended so the model can tell padding from physics.  The loss is
  still computed only on the real 11664 cells.
* upstream consumes the state field and appends normalised x/y/z/t channels
  itself; our static geometry/wind features ride along as extra input channels
  so every baseline sees the same inputs.
* the model predicts a **residual** (``previous_state + delta``) like the other
  persistent baselines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "dpot"


def _load_backbone():
    root = str(VENDOR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.dpot3d import DPOTNet3D  # noqa: E402

    return DPOTNet3D


class WaterLilyDPOT(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4).

    Parameters mirror ``DPOTNet3D``; ``img_size``/``patch_size`` are derived from
    ``cube``/``patch_size`` so the cube constraint stays explicit.
    """

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = (18, 18, 36),
        cube: int | None = None,
        patch_size: int = 6,
        in_channels: int = 16,
        out_channels: int = 4,
        embed_dim: int = 256,
        depth: int = 8,
        modes: int = 4,
        n_blocks: int = 4,
        mlp_ratio: float = 1.0,
        out_layer_dim: int = 32,
        mixing_type: str = "afno",
        time_agg: str = "exp_mlp",
        act: str = "gelu",
        residual: bool = True,
        pad_mask: bool = True,
    ) -> None:
        super().__init__()
        nx, ny, nz = (int(v) for v in grid)
        self.grid = (nx, ny, nz)
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError("patch_size must be >= 1")
        if cube:
            self.cube = int(cube)
        else:
            # Cubic patch grid that covers the largest axis and stays divisible
            # by patch_size (e.g. 52 -> 54 for patch_size=6).
            largest = max(nx, ny, nz)
            self.cube = ((largest + self.patch_size - 1) // self.patch_size) * self.patch_size
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.residual = bool(residual)
        self.pad_mask = bool(pad_mask)
        if self.cube % self.patch_size != 0:
            raise ValueError("cube must be divisible by patch_size")
        if self.cube < max(nx, ny, nz):
            raise ValueError("cube must cover the whole grid")
        backbone_in = self.in_channels + (1 if self.pad_mask else 0)
        self.backbone = _load_backbone()(
            img_size=self.cube,
            patch_size=self.patch_size,
            mixing_type=mixing_type,
            in_channels=backbone_in,
            out_channels=self.out_channels,
            in_timesteps=1,
            out_timesteps=1,
            n_blocks=int(n_blocks),
            embed_dim=int(embed_dim),
            out_layer_dim=int(out_layer_dim),
            depth=int(depth),
            modes=int(modes),
            mlp_ratio=float(mlp_ratio),
            n_cls=1,
            normalize=False,
            act=act,
            time_agg=time_agg,
        )
        self.model_name = "dpot"
        self.state_dim = self.out_channels
        #: kept for the run manifest / eval-time shape checks
        self.mesh_shape = self.grid

    def forward(
        self,
        query_xyz: torch.Tensor | None,
        features: torch.Tensor,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` is ignored (see module doc)."""
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        batch, points, channels = fx.shape
        nx, ny, nz = self.grid
        if points != nx * ny * nz:
            raise ValueError(f"expected {nx * ny * nz} points, got {points}")
        previous = fx[..., : self.out_channels]

        grid = fx.reshape(batch, nx, ny, nz, channels).permute(0, 4, 1, 2, 3)
        if self.pad_mask:
            real = torch.ones(
                (batch, 1, nx, ny, nz), dtype=grid.dtype, device=grid.device
            )
            grid = torch.cat((grid, real), dim=1)
        if (self.cube, self.cube, self.cube) != (nx, ny, nz):
            grid = F.pad(
                grid,
                (0, self.cube - nz, 0, self.cube - ny, 0, self.cube - nx),
            )

        source = grid.permute(0, 2, 3, 4, 1).unsqueeze(4).contiguous()
        prediction = self.backbone(source)
        # DPOTNet3D returns [B, X, Y, Z, T, C] (see vendor/dpot/models/dpot3d.py).
        if prediction.ndim != 6 or prediction.shape[1:4] != (
            self.cube,
            self.cube,
            self.cube,
        ):
            raise ValueError(
                f"DPOTNet3D returned {tuple(prediction.shape)}, expected a "
                f"{self.cube}^3 grid"
            )
        real = prediction[:, :nx, :ny, :nz, 0, :].reshape(
            batch, points, self.out_channels
        )
        result = previous + real if self.residual else real
        return result[0] if squeeze else result


def build_waterlily_dpot(**overrides) -> nn.Module:
    """DPOT-3D with a cube auto-derived from the data grid."""
    kwargs = {
        "grid": (18, 18, 36),
        "cube": None,
        "patch_size": 6,
        "in_channels": 16,
        "out_channels": 4,
        "embed_dim": 256,
        "depth": 8,
        "modes": 4,
        "n_blocks": 4,
    }
    kwargs.update(overrides)
    return WaterLilyDPOT(**kwargs)
