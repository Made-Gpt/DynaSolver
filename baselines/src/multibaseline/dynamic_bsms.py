"""Dynamic-surface BSMS with fixed reference topology.

The official BSMS adapter registers one static point set and derives edge
geometry from it.  Persistent surface nodes move every frame, so this module
keeps the reference hierarchy's edges/parents (topology) but recomputes node
positions for every sample: the base level uses the current combined
volume+surface coordinates and coarser levels are average pools of the current
level positions through the reference parent maps.
"""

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


class _EdgeMessageBlock(nn.Module):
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
        geometry = torch.cat(
            (direction, torch.linalg.vector_norm(direction, dim=-1, keepdim=True)), dim=-1
        )
        message = self.edge_mlp(
            torch.cat((state[:, source], state[:, target], geometry.unsqueeze(0).expand(state.shape[0], -1, -1)), dim=-1)
        )
        if edge_gate is not None:
            message = message * edge_gate.unsqueeze(-1)
        aggregate = torch.zeros_like(state)
        aggregate.index_add_(1, target, message)
        if edge_gate is None:
            degree = torch.zeros(state.shape[1], dtype=state.dtype, device=state.device)
            degree.index_add_(0, target, torch.ones_like(target, dtype=state.dtype))
            aggregate = aggregate / degree.clamp_min(1).view(1, -1, 1)
        else:
            # Per-sample normalisation.  ``edge_gate`` is [B, E] (the fluid mask
            # of each sample's own edge), so collapsing it with ``mean(dim=0)``
            # made the aggregation depend on which *other* samples shared the
            # batch: the same frame scored differently alone and in a group of
            # four.  The gate now stays per-sample.
            degree = state.new_zeros((state.shape[0], state.shape[1]))
            degree.index_add_(1, target, edge_gate.to(state.dtype))
            aggregate = aggregate / degree.clamp_min(1.0e-6).unsqueeze(-1)
        return state + self.node_mlp(torch.cat((state, aggregate), dim=-1))


class DynamicSurfaceBSMS(nn.Module):
    def __init__(
        self,
        hierarchy: GraphHierarchy,
        *,
        state_dim: int = 4,
        static_dim: int = 11,
        boundary_dim: int = 9,
        width: int = 96,
        blocks_per_level: int = 2,
    ) -> None:
        super().__init__()
        if len(hierarchy.levels) < 2:
            raise ValueError("hierarchy needs fine and coarse levels")
        self.level_count = len(hierarchy.levels)
        self.encoder = _MLP(state_dim + static_dim + boundary_dim, width, width)
        self.decoder = _MLP(width, state_dim, width)
        self.down_blocks = nn.ModuleList(
            nn.ModuleList(_EdgeMessageBlock(width) for _ in range(blocks_per_level))
            for _ in range(self.level_count)
        )
        self.up_blocks = nn.ModuleList(
            nn.ModuleList(_EdgeMessageBlock(width) for _ in range(blocks_per_level))
            for _ in range(self.level_count - 1)
        )
        for index, level in enumerate(hierarchy.levels):
            self.register_buffer(f"edges_{index}", torch.from_numpy(level.edges), persistent=False)
            if level.parent is not None:
                self.register_buffer(f"parent_{index}", torch.from_numpy(level.parent), persistent=False)

    @staticmethod
    def _mean_pool(values: torch.Tensor, parent: torch.Tensor, coarse_count: int) -> torch.Tensor:
        pooled = values.new_zeros((values.shape[0], coarse_count, values.shape[-1]))
        pooled.index_add_(1, parent, values)
        counts = values.new_zeros(coarse_count)
        counts.index_add_(0, parent, torch.ones_like(parent, dtype=values.dtype))
        return pooled / counts.clamp_min(1).view(1, -1, 1)

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        state = self.encoder(
            torch.cat((previous_state, static_fx, boundary_feat), dim=-1)
        )
        # Dynamic per-sample positions through the fixed reference topology.
        level_positions: list[torch.Tensor] = [query_xyz[0]]
        for level in range(self.level_count - 1):
            parent = getattr(self, f"parent_{level}")
            coarse_count = int(parent.max().item()) + 1
            level_positions.append(
                self._mean_pool(level_positions[-1].unsqueeze(0), parent, coarse_count)[0]
            )
        skips: list[torch.Tensor] = []
        for level in range(self.level_count - 1):
            edges = getattr(self, f"edges_{level}")
            edge_gate = None
            if level == 0:
                source, target = edges[0], edges[1]
                current_fluid = boundary_feat[..., 5].clamp(0, 1)
                next_fluid = boundary_feat[..., 6].clamp(0, 1)
                edge_gate = current_fluid[:, source] * next_fluid[:, target]
            for block in self.down_blocks[level]:
                state = block(state, level_positions[level], edges, edge_gate)
            skips.append(state)
            parent = getattr(self, f"parent_{level}")
            coarse_count = level_positions[level + 1].shape[0]
            state = self._mean_pool(state, parent, coarse_count)
        final_edges = getattr(self, f"edges_{self.level_count - 1}")
        for block in self.down_blocks[-1]:
            state = block(state, level_positions[-1], final_edges)
        for reverse_level in range(self.level_count - 2, -1, -1):
            parent = getattr(self, f"parent_{reverse_level}")
            state = state.index_select(1, parent) + skips[reverse_level]
            edges = getattr(self, f"edges_{reverse_level}")
            for block in self.up_blocks[reverse_level]:
                state = block(state, level_positions[reverse_level], edges)
        # ``state`` is [B, N, width]; decoding only ``state[0]`` and
        # broadcasting the result handed *every* sample in the batch the delta
        # computed from sample 0.  With the trainer's default
        # ``--batch-forward`` (B=4) that is three quarters of the targets wrong
        # by construction, and the measured consequence was a run frozen at
        # 0.96x persistence for 174 epochs.  Decode the whole batch.
        return previous_state + self.decoder(state)
