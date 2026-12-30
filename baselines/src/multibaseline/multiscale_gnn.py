from __future__ import annotations

import torch
from torch import nn

from .graphs import GraphHierarchy


class _MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class EdgeMessageBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.edge_mlp = _MLP(width * 2 + 4, width, width)
        self.node_mlp = _MLP(width * 2, width, width)

    def forward(
        self,
        state: torch.Tensor,
        positions: torch.Tensor,
        edges: torch.Tensor,
        edge_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source, target = edges[0], edges[1]
        direction = positions[source] - positions[target]
        geometry = torch.cat((direction, torch.linalg.vector_norm(direction, dim=-1, keepdim=True)), dim=-1)
        message_input = torch.cat(
            (state[:, source], state[:, target], geometry.unsqueeze(0).expand(state.shape[0], -1, -1)),
            dim=-1,
        )
        message = self.edge_mlp(message_input)
        if edge_gate is not None:
            message = message * edge_gate.unsqueeze(-1)
        aggregate = torch.zeros_like(state)
        aggregate.index_add_(1, target, message)
        degree = torch.zeros(state.shape[1], dtype=state.dtype, device=state.device)
        if edge_gate is None:
            degree.index_add_(0, target, torch.ones_like(target, dtype=state.dtype))
            aggregate = aggregate / degree.clamp_min(1).view(1, -1, 1)
        else:
            degree.index_add_(0, target, edge_gate.mean(dim=0))
            aggregate = aggregate / degree.clamp_min(1.0e-6).view(1, -1, 1)
        return state + self.node_mlp(torch.cat((state, aggregate), dim=-1))


class MultiScaleEulerianGNN(nn.Module):
    """Point-bank BSMS adapter; MuS-GNN uses upstream code only."""

    def __init__(
        self,
        hierarchy: GraphHierarchy,
        *,
        state_dim: int = 4,
        static_dim: int = 11,
        boundary_dim: int = 8,
        width: int = 96,
        blocks_per_level: int = 2,
    ) -> None:
        super().__init__()
        if len(hierarchy.levels) < 2:
            raise ValueError("hierarchy needs fine and coarse levels")
        self.name = f"{hierarchy.kind}_gnn"
        self.state_dim = state_dim
        self.level_count = len(hierarchy.levels)
        self.encoder = _MLP(state_dim + static_dim + boundary_dim, width, width)
        self.decoder = _MLP(width, state_dim, width)
        self.down_blocks = nn.ModuleList(
            nn.ModuleList(EdgeMessageBlock(width) for _ in range(blocks_per_level))
            for _ in range(self.level_count)
        )
        self.up_blocks = nn.ModuleList(
            nn.ModuleList(EdgeMessageBlock(width) for _ in range(blocks_per_level))
            for _ in range(self.level_count - 1)
        )
        for index, level in enumerate(hierarchy.levels):
            self.register_buffer(f"positions_{index}", torch.from_numpy(level.points), persistent=False)
            self.register_buffer(f"edges_{index}", torch.from_numpy(level.edges), persistent=False)
            if level.parent is not None:
                self.register_buffer(f"parent_{index}", torch.from_numpy(level.parent), persistent=False)

    def _positions(self, index: int) -> torch.Tensor:
        return getattr(self, f"positions_{index}")

    def _edges(self, index: int) -> torch.Tensor:
        return getattr(self, f"edges_{index}")

    @staticmethod
    def _pool(state: torch.Tensor, parent: torch.Tensor, coarse_count: int) -> torch.Tensor:
        pooled = state.new_zeros((state.shape[0], coarse_count, state.shape[-1]))
        pooled.index_add_(1, parent, state)
        counts = state.new_zeros(coarse_count)
        counts.index_add_(0, parent, torch.ones_like(parent, dtype=state.dtype))
        return pooled / counts.clamp_min(1).view(1, -1, 1)

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        del query_xyz
        state = self.encoder(torch.cat((previous_state, static_fx, boundary_feat), dim=-1))
        skips: list[torch.Tensor] = []
        for level in range(self.level_count - 1):
            edges = self._edges(level)
            edge_gate = None
            if level == 0:
                source, target = edges[0], edges[1]
                current_fluid = boundary_feat[..., 5].clamp(0, 1)
                next_fluid = boundary_feat[..., 6].clamp(0, 1)
                edge_gate = current_fluid[:, source] * next_fluid[:, target]
            for block in self.down_blocks[level]:
                state = block(state, self._positions(level), edges, edge_gate)
            skips.append(state)
            parent = getattr(self, f"parent_{level}")
            state = self._pool(state, parent, self._positions(level + 1).shape[0])

        for block in self.down_blocks[-1]:
            state = block(state, self._positions(self.level_count - 1), self._edges(self.level_count - 1))

        for reverse_level in range(self.level_count - 2, -1, -1):
            parent = getattr(self, f"parent_{reverse_level}")
            upsampled = state.index_select(1, parent)
            state = upsampled + skips[reverse_level]
            for block in self.up_blocks[reverse_level]:
                state = block(state, self._positions(reverse_level), self._edges(reverse_level))
        return previous_state + self.decoder(state)
