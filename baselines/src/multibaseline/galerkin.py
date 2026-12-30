from __future__ import annotations

import math

import torch
from torch import nn


class GalerkinAttention(nn.Module):
    """Linear Galerkin attention based on vendor/galerkin-transformer.

    The vendor implementation computes Q(K^T V), so its cost is linear in
    the number of point tokens. Coordinates are injected before attention;
    this is the point-token adaptation used for the irregular G1 point bank.
    """

    def __init__(self, width: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.key_norm = nn.LayerNorm(self.head_width)
        self.value_norm = nn.LayerNorm(self.head_width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, points, _ = value.shape
        query, key, val = self.qkv(value).chunk(3, dim=-1)
        query = query.view(batch, points, self.heads, self.head_width).transpose(1, 2)
        key = key.view(batch, points, self.heads, self.head_width).transpose(1, 2)
        val = val.view(batch, points, self.heads, self.head_width).transpose(1, 2)
        key = self.key_norm(key)
        val = self.value_norm(val)
        projected = torch.matmul(key.transpose(-2, -1), val) / math.sqrt(points)
        attended = torch.matmul(query, projected)
        attended = attended.transpose(1, 2).reshape(batch, points, self.width)
        return self.out(self.dropout(attended))


class GalerkinBlock(nn.Module):
    def __init__(self, width: int, heads: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = GalerkinAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        hidden = width * mlp_ratio
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.attention(self.norm1(value))
        return value + self.ffn(self.norm2(value))


class PointGalerkinTransformer(nn.Module):
    """Galerkin Transformer adapter for G1's irregular Eulerian point bank."""

    name = "gk_transformer_point"

    def __init__(
        self,
        *,
        state_dim: int = 4,
        static_dim: int = 11,
        boundary_dim: int = 8,
        width: int = 96,
        heads: int = 4,
        layers: int = 4,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be positive")
        input_dim = state_dim + static_dim + boundary_dim
        self.encoder = nn.Linear(input_dim, width)
        self.position = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            GalerkinBlock(width, heads, mlp_ratio) for _ in range(layers)
        )
        self.decoder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, state_dim))

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        value = self.encoder(torch.cat((previous_state, static_fx, boundary_feat), dim=-1))
        value = value + self.position(query_xyz)
        for block in self.blocks:
            value = block(value)
        return previous_state + self.decoder(value)


class FourierFeatures(nn.Module):
    def __init__(self, frequencies: int = 8) -> None:
        super().__init__()
        scales = 2.0 ** torch.arange(frequencies, dtype=torch.float32)
        self.register_buffer("scales", scales)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        angles = value.unsqueeze(-1) * self.scales * math.pi
        encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return encoded.flatten(-2)


class PointGalerkinTransformerV2(nn.Module):
    """Stronger irregular-point Galerkin Transformer adapter."""

    name = "gk_transformer_v2"

    def __init__(
        self,
        *,
        state_dim: int = 4,
        static_dim: int = 11,
        boundary_dim: int = 8,
        width: int = 160,
        heads: int = 5,
        layers: int = 6,
        mlp_ratio: int = 3,
        coord_frequencies: int = 8,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.fourier = FourierFeatures(coord_frequencies)
        coord_dim = 3 + 3 * coord_frequencies * 2
        input_dim = state_dim + static_dim + boundary_dim + coord_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            GalerkinBlock(width, heads, mlp_ratio) for _ in range(layers)
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, state_dim),
        )

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        coord_features = torch.cat((query_xyz, self.fourier(query_xyz)), dim=-1)
        value = self.encoder(
            torch.cat((previous_state, static_fx, boundary_feat, coord_features), dim=-1)
        )
        for block in self.blocks:
            value = block(value)
        return previous_state + self.decoder(value)
