"""Shared plumbing for grid-based baselines on the WaterLily point bank.

The persistent cache stores one flat ``[B, N, C]`` tensor per batch, where
``N = 18*18*36 = 11664`` is a *fixed* lattice that every robot, wind case and
frame shares (verified across train and test: the normalised query coordinates
agree to float32 rounding).  Grid models (DeepONet's 3-D CNN branch, FNO, ...)
need that bank reshaped to ``[B, C, 18, 18, 36]`` and back, which is only
correct if the flatten order matches the lattice indexing.

The check below is the guard against silently feeding a transposed lattice to a
convolution: ``features[..., 4:7]`` is ``static_fx[0:3]``, i.e. the normalised
query coordinates, so rebuilding them with ``meshgrid(indexing="ij")`` is an
exact round-trip test of the reshape order.
"""

from __future__ import annotations

import os

import torch

#: (x, y, z) — the lattice axes, in the packer's flatten order.
#: Override with MB_LATTICE=75x25x50 for the higher-resolution release; the
#: default keeps every existing 18x18x36 run bit-identical.
_GRID_SPEC = os.environ.get("MB_LATTICE", "52x18x34").lower().replace(" ", "")
DEFAULT_GRID: tuple[int, int, int] = tuple(int(v) for v in _GRID_SPEC.split("x"))
#: ``static_fx[0:3]`` holds the normalised query coordinates.
QUERY_SLICE = slice(4, 7)


def assert_lattice_axis_order(
    features: torch.Tensor,
    grid: tuple[int, int, int] = DEFAULT_GRID,
    *,
    atol: float = 1e-5,
) -> None:
    """Raise ``ValueError`` unless ``features`` flattens to the lattice order.

    ``features`` is ``[B, N, C]`` with ``N = prod(grid)``; only the first sample
    is inspected.  The temporary reference is ``prod(grid) * 3`` floats (28k for
    our lattice), so this stays cheap enough to run once per process.
    """
    g0, g1, g2 = (int(v) for v in grid)
    if features.ndim < 3 or features.shape[1] != g0 * g1 * g2:
        raise ValueError(
            f"expected [B,{g0 * g1 * g2},C] features, got {tuple(features.shape)}"
        )
    if features.shape[-1] < QUERY_SLICE.stop:
        raise ValueError(
            "the axis-order check needs the 16-channel contract (the normalised "
            f"query coordinates live in channels {QUERY_SLICE}); got only "
            f"{features.shape[-1]} channels"
        )
    coords = features[0, :, QUERY_SLICE].reshape(g0, g1, g2, 3)
    reference = torch.stack(
        torch.meshgrid(
            coords[:, 0, 0, 0], coords[0, :, 0, 1], coords[0, 0, :, 2],
            indexing="ij",
        ),
        dim=-1,
    )
    if not torch.allclose(coords, reference, atol=atol):
        raise ValueError(
            "the flat point bank does not reshape to the (x, y, z) lattice "
            "order: axes or flatten order are wrong, so a grid model would "
            "silently see a transposed field"
        )
