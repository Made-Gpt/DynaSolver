"""RoboCFD-4D stores fields in (x, y, z) order. Preserve that order for grid models."""
from __future__ import annotations

import os
from pathlib import Path

import torch

_GRID_SPEC = os.environ.get("MB_LATTICE", "52x18x34").lower().replace(" ", "")
DEFAULT_GRID = tuple(int(v) for v in _GRID_SPEC.split("x"))
if len(DEFAULT_GRID) != 3 or min(DEFAULT_GRID) < 1:
    raise ValueError("MB_LATTICE must contain three positive dimensions, e.g. 52x18x34")
QUERY_SLICE = slice(4, 7)


def assert_lattice_axis_order(
    features: torch.Tensor,
    grid: tuple[int, int, int] = DEFAULT_GRID,
    *,
    atol: float = 1e-5,
) -> None:
    """Raise ``ValueError`` unless ``features`` flattens to the lattice order.

    ``features`` is ``[B, N, C]`` with ``N = prod(grid)``; only the first sample
    is inspected. The check runs on the first batch only.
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

def graph_cache_path(name: str, grid: tuple[int, int, int]) -> Path:
    """Keep generated graphs out of the source tree and separate different resolutions."""
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    shape = "x".join(map(str, grid))
    return root / "dynasolver" / "graphs" / f"{name}_{shape}.npz"
