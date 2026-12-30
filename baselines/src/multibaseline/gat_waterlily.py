"""Graph Attention Network (GAT) on the WaterLily lattice.

Upstream reference: Velickovic, Cucurull, Casanova, Romero, Lio & Bengio,
*Graph Attention Networks*, ICLR 2018 (arXiv:1710.10903); the authors' code is
``github.com/PetarV-/GAT`` (TensorFlow).  The PyTorch implementation used here is
``torch_geometric.nn.GATConv`` -- the de-facto reference PyTorch port, and
already a dependency of this workspace (the GAOT-3D and BSMS arms import
``torch_geometric``), so the arm adds **no** new dependency.

Why this arm.  The table says locality is not enough (U-Net, CNO, DilResNet all
beat the global-mixing operators) and that attention over a *mesh* is weak here
(GAOT-3D 0.839x, GK-Transformer 0.638x, GraphViT 0.54x and still falling).  GAT is
the oldest and most widely cited member of that family, and it is the cleanest
control for "is it attention itself, or the learned token mixing on a lattice":
it is plain multi-head attention over a fixed 6-NN graph, with no hierarchical
coarsening (unlike GraphViT), no spectral basis (unlike GK-Transformer) and no
learned latent queries (unlike Transolver/GAOT).

Faithfulness notes:

* released GAT is **node-feature only**: the attention coefficient is
  ``LeakyReLU(a^T [W h_i || W h_j])`` over the two endpoint features, with no
  edge features and no positional encoding.  We keep exactly that; the only
  extra input is each node's coordinate appended to its features, which is
  standard ``GATConv`` usage and changes no layer.
* released defaults kept: multi-head attention, ELU nonlinearity, ``concat=True``
  in the hidden layers and head-averaging in the output layer,
  ``negative_slope=0.2``, self-loops added.  Two recorded deviations: attention
  dropout is 0 (every arm in this suite trains without dropout) and the hidden
  width is widened from the paper's PPI settings so the parameter count lands in
  this table's range.
* graph: the fixed 18x18x36 lattice -> k-NN graph (k=6, i.e. the 6 lattice
  neighbours), built once and cached.  The point set is identical in every frame,
  so the graph is static -- the same assumption the GraphViT arm uses.

Output is the absolute next field; ``residual=True`` is available but not used in
the headline table (no residual/ablation arms are being run).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order

#: 6-NN: the face neighbours of a lattice node (matches the GraphViT arm's k=6).
DEFAULT_K = 6
DEFAULT_HIDDEN = 128
DEFAULT_HEADS = 8
DEFAULT_LAYERS = 3
DEFAULT_NEGATIVE_SLOPE = 0.2
GRAPH_CACHE = (
    Path(__file__).resolve().parents[2]
    / "metadata"
    / "graphs"
    / "waterlily18_grid18_n11664_gat_k6.npz"
)


def build_lattice_knn_edges(
    grid: tuple[int, int, int] = DEFAULT_GRID,
    *,
    k: int = DEFAULT_K,
    cache: Path = GRAPH_CACHE,
) -> np.ndarray:
    """``[2, E]`` edge_index of the k-NN lattice graph (cached to disk).

    Built with a KD-tree on the axis-aligned node coordinates, then symmetrised,
    which on a rectangular lattice reproduces the 6 face neighbours exactly.
    """
    cache = Path(cache)
    if cache.is_file():
        with np.load(cache) as data:
            return data["edge_index"]
    from scipy.spatial import cKDTree

    axes = [np.linspace(0.0, 1.0, size) for size in grid]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    nodes = len(mesh)
    _, neighbours = cKDTree(mesh).query(mesh, k=k + 1, workers=1)
    neighbours = np.asarray(neighbours)[:, 1:]
    source = np.repeat(np.arange(nodes, dtype=np.int64), k)
    target = neighbours.reshape(-1).astype(np.int64)
    # symmetrise (the KD-tree query is directed)
    edge_index = np.stack(
        (np.concatenate((source, target)), np.concatenate((target, source))), axis=0
    ).astype(np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, edge_index=edge_index, nodes=nodes, k=k)
    return edge_index


def _norm_layer(kind: str | None, channels: int) -> nn.Module:
    if kind is None:
        return nn.Identity()
    if kind == "layer":
        return nn.LayerNorm(channels)
    if kind == "batch":
        return nn.BatchNorm1d(channels)
    raise ValueError(f"unknown norm {kind!r}; use None, 'layer' or 'batch'")


class WaterLilyGAT(nn.Module):
    """``[previous_state(4), static_fx(11), node_type(1)]`` -> next state (4)."""

    name = "gat"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        output_channels: int = 4,
        hidden: int = DEFAULT_HIDDEN,
        heads: int = DEFAULT_HEADS,
        layers: int = DEFAULT_LAYERS,
        dropout: float = 0.0,
        negative_slope: float = DEFAULT_NEGATIVE_SLOPE,
        use_coords: bool = True,
        norm: str | None = None,
        residual: bool = False,
        knn: int = DEFAULT_K,
        cache: Path = GRAPH_CACHE,
        check_axis_order: bool = True,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GATConv

        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.residual = bool(residual)
        self.model_name = "gat_res" if self.residual else "gat"
        self.mesh_shape = self.grid
        self.use_coords = bool(use_coords)
        self._checked = not bool(check_axis_order)

        edge_index = build_lattice_knn_edges(self.grid, k=int(knn), cache=cache)
        self.register_buffer(
            "edge_index", torch.as_tensor(edge_index, dtype=torch.long), persistent=False
        )

        in_dim = self.input_channels + (3 if self.use_coords else 0)
        width = int(hidden)
        n_heads = int(heads)
        depth = max(int(layers), 1)
        self.convs = nn.ModuleList(
            [
                GATConv(
                    in_dim if layer == 0 else width * n_heads,
                    self.output_channels if layer == depth - 1 else width,
                    heads=1 if layer == depth - 1 else n_heads,
                    concat=layer != depth - 1,
                    negative_slope=float(negative_slope),
                    dropout=float(dropout),
                    add_self_loops=True,
                    bias=True,
                )
                for layer in range(depth)
            ]
        )
        # ELU + optional norm between hidden layers, as in the released model.
        self.norms = nn.ModuleList(
            [_norm_layer(norm, width * n_heads) for _ in range(depth - 1)]
        )
        self.acts = nn.ModuleList([nn.ELU() for _ in range(depth - 1)])

    def _assert_axis_order(self, features: torch.Tensor) -> None:
        assert_lattice_axis_order(features, self.grid)
        self._checked = True

    def forward(
        self,
        query_xyz: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        """``features`` [B,N,C] or [N,C]; ``query_xyz`` [B,N,3] or [N,3]."""
        if features is None:
            raise ValueError("WaterLilyGAT needs the query-family feature vector")
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        batch, points, channels = fx.shape
        if channels != self.input_channels:
            raise ValueError(
                f"expected {self.input_channels} feature channels, got {channels}"
            )
        if int(np.prod(self.grid)) != points:
            raise ValueError(f"expected {self.grid} points, got {points}")
        if not self._checked:
            self._assert_axis_order(fx)

        node = fx
        if self.use_coords:
            if query_xyz is None:
                raise ValueError("GAT with use_coords needs the node coordinates")
            xyz = query_xyz.unsqueeze(0) if query_xyz.ndim == 2 else query_xyz
            if xyz.shape[:2] != (batch, points):
                raise ValueError(
                    f"coordinate batch {tuple(xyz.shape)} does not match features "
                    f"{(batch, points, channels)}"
                )
            node = torch.cat((fx, xyz.to(fx.dtype)), dim=-1)

        # One GATConv call per batch: offset the shared edge_index per sample so
        # message passing stays inside each graph (no cross-sample edges).
        offsets = torch.arange(batch, device=node.device, dtype=torch.long) * points
        edge_index = (self.edge_index.to(node.device)[None] + offsets[:, None, None])
        edge_index = edge_index.reshape(2, -1)

        h = node.reshape(batch * points, -1)
        for layer, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if layer < len(self.norms):
                h = self.acts[layer](self.norms[layer](h))
        result = h.reshape(batch, points, self.output_channels)
        if self.residual:
            result = result + fx[..., : self.output_channels]
        return result[0] if squeeze else result


def build_official_gat_waterlily(**overrides) -> nn.Module:
    """GAT sized for our 18x18x36 lattice (absolute output, 6-NN graph).

    ``hidden=128`` with 8 heads and three layers is ~1.08M parameters, i.e. the
    same range as UNO (1.55M) / Transolver (1.51M); the released PPI settings
    (8 heads, 8 hidden units per head) would be ~40k here.
    """
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_channels": 4,
        "hidden": DEFAULT_HIDDEN,
        "heads": DEFAULT_HEADS,
        "layers": DEFAULT_LAYERS,
        "dropout": 0.0,
        "negative_slope": DEFAULT_NEGATIVE_SLOPE,
        "use_coords": True,
        "norm": None,
        "residual": False,
        "knn": DEFAULT_K,
    }
    kwargs.update(overrides)
    return WaterLilyGAT(**kwargs)
