"""Dynamic-graph MGN-kNN / SDF-GNS surrogates for persistent surfaces.

The reference Eulerian graph surrogates register one static point bank and one
edge index.  With a persistent surface that moves between frames, edges and
edge geometry must be recomputed per transition.  This module keeps the same
encoder/processor/decoder architecture and hyperparameters as the reference
models and only makes the kNN graph dynamic; a point-type channel is appended
so surface and volume nodes remain distinguishable.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class _GraphProcessor(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, *, boundary_dim: int = 0) -> None:
        super().__init__()
        self.edge_mlp = _MLP(hidden * 2 + edge_dim, hidden, hidden)
        self.node_mlp = _MLP(hidden * 2 + boundary_dim, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        boundary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source, target = edge_index
        message = self.edge_mlp(
            torch.cat((nodes[:, source], nodes[:, target], edge_attr), dim=-1)
        )
        aggregate = nodes.new_zeros(nodes.shape)
        aggregate.index_add_(1, target, message)
        degree = nodes.new_zeros((nodes.shape[1], 1))
        degree.index_add_(0, target, nodes.new_ones((target.numel(), 1)))
        aggregate = aggregate / degree.clamp_min(1.0)
        pieces = [nodes, aggregate]
        if boundary is not None:
            pieces.append(boundary)
        updated = self.node_mlp(torch.cat(pieces, dim=-1))
        return self.norm(nodes + updated)


class DynamicGraphSurrogate(nn.Module):
    """Workspace MGN-kNN / SDF-GNS variant with per-sample dynamic kNN."""

    def __init__(
        self,
        *,
        variant: str,
        state_dim: int = 4,
        static_dim: int = 11,
        boundary_dim: int = 8,
        type_dim: int = 1,
        k: int = 16,
        hidden: int = 96,
        processors: int = 3,
    ) -> None:
        super().__init__()
        if variant not in {"mgn_knn", "sdf_gns"}:
            raise ValueError(variant)
        self.variant = variant
        self.k = int(k)
        input_dim = state_dim + static_dim + boundary_dim + type_dim
        self.encoder = _MLP(input_dim, hidden, hidden)
        self.edge_attr_dim = 4  # delta_xyz (3) + norm (1)
        self.processors = nn.ModuleList(
            _GraphProcessor(
                hidden,
                self.edge_attr_dim,
                boundary_dim=(boundary_dim if variant == "sdf_gns" else 0),
            )
            for _ in range(processors)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, state_dim)
        )

    def _edges(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        points = xyz.detach().cpu().numpy()
        tree = cKDTree(points)
        _, neighbours = tree.query(points, k=self.k + 1, workers=1)
        neighbours = np.asarray(neighbours)[:, 1:]
        source = np.repeat(np.arange(points.shape[0], dtype=np.int64), self.k)
        target = neighbours.reshape(-1).astype(np.int64)
        edge = np.stack((source, target), axis=0)
        reverse = np.stack((target, source), axis=0)
        edge = torch.from_numpy(np.concatenate((edge, reverse), axis=1)).to(xyz.device)
        src, dst = edge
        delta = xyz[src] - xyz[dst]
        edge_attr = torch.cat(
            (delta, torch.linalg.vector_norm(delta, dim=-1, keepdim=True)), dim=-1
        )
        return edge, edge_attr

    def forward(
        self,
        *,
        xyz: torch.Tensor,
        previous_state: torch.Tensor,
        static_fx: torch.Tensor,
        boundary_feat: torch.Tensor,
        node_type: torch.Tensor,
    ) -> torch.Tensor:
        if xyz.ndim != 2:
            raise ValueError("expected [N,3] tensors")
        nodes = torch.cat(
            (previous_state, static_fx, boundary_feat, node_type.unsqueeze(-1)), dim=-1
        )
        nodes = self.encoder(nodes).unsqueeze(0)
        edge_index, edge_attr = self._edges(xyz)
        edge_attr = edge_attr.unsqueeze(0)
        for processor in self.processors:
            boundary = (
                boundary_feat.unsqueeze(0) if self.variant == "sdf_gns" else None
            )
            nodes = processor(nodes, edge_index, edge_attr, boundary)
        delta = self.decoder(nodes[0])
        return previous_state + delta
