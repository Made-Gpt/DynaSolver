"""V1: persistent surface-conditioned DynamicTransolver.

This is the intermediate scheme described in the V1 revision notes: keep the
V0 volume input contract, the three independent input heads, the Transolver
physics-attention trunk and the residual volume update, and insert a
surface-to-volume condition fusion in front of the trunk.

Data flow:

    persistent surface -> surface encoder -> H_s ------------------+
                                                                  v
    volume inputs -> three input heads -> H_v -> local cross attention
                                                                  |
                                                                  v
                       GELU -> Linear(512,256) -> Transolver slice trunk -> residual head

The fusion lives on the 512-wide stem, exactly as in the V1 note: the three V0
input heads are summed into a 512-d pre-activation, the surface conditioning is
added there, and only then does ``GELU -> Linear(512, 256)`` open the trunk.

The fusion is a *sparse* kNN cross attention: the full ``Nv x Ns`` attention
matrix is never materialised, matching the V1 note that the fusion must use a
near-wall neighbourhood, radius graph or kNN instead.

Design notes / deliberate choices (see docs/DYNAMIC_TRANSOLVER_V1_PERSISTENT_SURFACE_ZH.md):

* ``surface_state_raw`` is a CFD-interpolated target-related field and is *not*
  a forward input here, exactly as the V1 note requires.
* ``surface_link_id`` is the only categorical persistent field (it identifies
  the rigid body).  ``surface_tri_id`` is mesh-face bookkeeping with robot-local
  numbering, so it enters as a normalised scalar rather than an embedding.
* Surface positions are normalised by the volume bbox, so volume and surface
  points live in the same ``[0,1]^3`` frame and the kNN metric is meaningful.
* Wall velocity is kept in raw m/s, consistent with the V0 volume branch where
  ``boundary_feat[2:5]`` is the raw wall velocity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import trunc_normal_

DYNASOLVER_PKG = Path(__file__).resolve().parents[3] / "dynasolver"
if str(DYNASOLVER_PKG) not in sys.path:
    sys.path.insert(0, str(DYNASOLVER_PKG))

from multibaseline.transolver_backbone import MLP, Transolver_block  # noqa: E402


SURFACE_EDGE_DIM = 10  # displacement (3) + distance (1) + normal (3) + wall velocity (3)


class SurfaceEncoder(nn.Module):
    """Encode the persistent surface bank into per-material-point latents.

    Inputs are the five persistent identity fields (link/triangle/barycentric
    and link-local position/normal) plus the per-frame pose, normal and known
    wall velocity.  The encoder is a geometry-condition encoder; it does not
    predict any surface state.
    """

    def __init__(self, hidden_dim: int, link_slots: int, link_dim: int = 32, tri_scale: float = 8192.0):
        super().__init__()
        self.link_slots = int(link_slots)
        self.link_dim = int(link_dim)
        self.tri_scale = float(tri_scale)
        self.link_embed = nn.Embedding(self.link_slots, self.link_dim)
        # link embedding + tri id + barycentric + local xyz + local normal
        # + world xyz + sim xyz + world normal + wall velocity
        in_dim = self.link_dim + 1 + 3 + 3 + 3 + 3 + 3 + 3 + 3
        self.mlp = MLP(in_dim, hidden_dim * 2, hidden_dim, n_layers=0, res=False, act="gelu")

    def forward(
        self,
        link_id: torch.Tensor,
        tri_id: torch.Tensor,
        barycentric: torch.Tensor,
        local_xyz: torch.Tensor,
        local_normal: torch.Tensor,
        xyz_world: torch.Tensor,
        xyz_sim: torch.Tensor,
        normal_world: torch.Tensor,
        wall_velocity: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if int(link_id.max().item()) >= self.link_slots:
            raise ValueError(
                f"surface link id {int(link_id.max().item())} exceeds the {self.link_slots} link slots"
            )
        features = torch.cat(
            (
                self.link_embed(link_id.long()),
                (tri_id.to(xyz_world.dtype) / self.tri_scale).unsqueeze(-1),
                barycentric,
                local_xyz,
                local_normal,
                xyz_world,
                xyz_sim,
                normal_world,
                wall_velocity,
            ),
            dim=-1,
        )
        return self.mlp(features) * valid_mask.unsqueeze(-1).to(xyz_world.dtype)


class SurfaceToVolumeFusion(nn.Module):
    """Sparse local cross attention from volume points onto nearby surface points.

    ``e_ij = [x_i - p_j, ||x_i - p_j||, n_j, wall_velocity_j]`` is injected into
    both the key and the value of the attention, so the surface geometry and the
    known wall motion modulate the volume latent directly.
    """

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        knn: int,
        *,
        dropout: float = 0.0,
        chunk: int = 1024,
        radius: float = 0.0,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.dim_head = self.hidden_dim // self.heads
        self.knn = int(knn)
        self.chunk = int(chunk)
        # Radius gate in metres; 0 disables it.  Without a gate every volume
        # point attends to its k nearest surface points no matter how far away
        # they are, which on this lattice means ~1.2 m for almost every point.
        self.radius = float(radius)
        self.query = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.key = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.value = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.edge = nn.Sequential(
            nn.Linear(SURFACE_EDGE_DIM, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.out = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.dropout = nn.Dropout(float(dropout))

    def _neighbour_index(self, volume_xyz: torch.Tensor, surface_xyz: torch.Tensor) -> torch.Tensor:
        """kNN indices [B, Nv, k] on the shared normalised coordinates."""
        batch, volume_points, _ = volume_xyz.shape
        surface_points = surface_xyz.shape[1]
        k = min(self.knn, surface_points)
        index = volume_xyz.new_empty((batch, volume_points, k), dtype=torch.long)
        for start in range(0, volume_points, self.chunk):
            stop = min(start + self.chunk, volume_points)
            distance = torch.cdist(volume_xyz[:, start:stop], surface_xyz)
            index[:, start:stop] = torch.topk(distance, k, dim=-1, largest=False).indices
        return index

    @staticmethod
    def _gather_neighbours(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        batch, volume_points, neighbours = index.shape
        flat = index.reshape(batch, volume_points * neighbours, 1).expand(-1, -1, values.shape[-1])
        return values.gather(1, flat).reshape(batch, volume_points, neighbours, values.shape[-1])

    def forward(
        self,
        volume_xyz: torch.Tensor,
        surface_xyz: torch.Tensor,
        surface_normal: torch.Tensor,
        surface_wall_velocity: torch.Tensor,
        surface_valid: torch.Tensor,
        volume_latent: torch.Tensor,
        surface_latent: torch.Tensor,
        extent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, volume_points, _ = volume_latent.shape
        index = self._neighbour_index(volume_xyz, surface_xyz)
        neighbour_xyz = self._gather_neighbours(surface_xyz, index)
        neighbour_normal = self._gather_neighbours(surface_normal, index)
        neighbour_wall = self._gather_neighbours(surface_wall_velocity, index)
        neighbour_valid = self._gather_neighbours(surface_valid.unsqueeze(-1), index).squeeze(-1) > 0.5
        neighbour_latent = self._gather_neighbours(surface_latent, index)

        offset = volume_xyz.unsqueeze(2) - neighbour_xyz
        if self.radius > 0.0:
            if extent is None:
                raise ValueError("a surface radius gate needs the per-axis domain extent")
            metric = (offset * extent.view(1, 1, 1, -1)).norm(dim=-1)
            neighbour_valid = neighbour_valid & (metric <= self.radius)
        edge = torch.cat((offset, offset.norm(dim=-1, keepdim=True), neighbour_normal, neighbour_wall), dim=-1)
        edge_latent = self.edge(edge)

        heads, dim_head = self.heads, self.dim_head
        query = self.query(volume_latent).reshape(batch, volume_points, 1, heads, dim_head)
        key = (self.key(neighbour_latent) + edge_latent).reshape(batch, volume_points, -1, heads, dim_head)
        value = (self.value(neighbour_latent) + edge_latent).reshape(batch, volume_points, -1, heads, dim_head)

        logits = (query * key).sum(dim=-1) / math.sqrt(dim_head)
        logits = logits.masked_fill(~neighbour_valid.unsqueeze(-1), float("-inf"))
        has_neighbour = neighbour_valid.any(dim=2)
        # Rows whose neighbours are all invalid would softmax to NaN; zero them out instead.
        logits = torch.where(has_neighbour[:, :, None, None], logits, torch.zeros_like(logits))
        weights = self.dropout(logits.softmax(dim=2))

        attended = (weights.unsqueeze(-1) * value).sum(dim=2).reshape(batch, volume_points, self.hidden_dim)
        return self.out(attended) * has_neighbour.unsqueeze(-1).to(attended.dtype)


class Model(nn.Module):
    """V1 residual Transolver that keeps the V0 volume branch and adds surface conditioning."""

    requires_surface_branch = True

    def __init__(self, args):
        super().__init__()
        if args.geotype != "unstructured":
            raise ValueError("DynamicTransolverV1 requires unstructured point sets")
        if args.space_dim != 3 or int(args.fun_dim) != 11:
            raise ValueError("DynamicTransolverV1 requires space_dim == 3 and fun_dim == 11")
        if int(args.state_dim) <= 0 or int(args.boundary_dim) <= 0:
            raise ValueError("state_dim and boundary_dim must be positive")

        self.__name__ = "DynamicTransolverV1"
        self.args = args
        self.state_dim = int(args.state_dim)
        self.fun_dim = int(args.fun_dim)
        self.boundary_dim = int(args.boundary_dim)
        hidden_dim = int(args.n_hidden)
        stem_dim = hidden_dim * 2
        self.link_slots = int(getattr(args, "surface_link_slots", 64))
        self.link_dim = int(getattr(args, "surface_link_dim", 32))
        self.knn = int(getattr(args, "surface_knn", 8))
        self.radius = float(getattr(args, "surface_radius", 0.0))

        # --- V0 volume embedding: three independent input heads, summed at 512 ---
        self.preprocess = MLP(
            self.fun_dim + args.space_dim,
            stem_dim,
            hidden_dim,
            n_layers=0,
            res=False,
            act=args.act,
        )
        self.state_proj = nn.Linear(self.state_dim, stem_dim, bias=False)
        self.boundary_proj = nn.Linear(self.boundary_dim, stem_dim, bias=False)

        # --- persistent surface branch and surface-to-volume fusion (512-wide stem) ---
        self.surface_encoder = SurfaceEncoder(stem_dim, self.link_slots, self.link_dim)
        self.fusion = SurfaceToVolumeFusion(
            stem_dim,
            int(args.n_heads),
            self.knn,
            dropout=float(args.dropout),
            chunk=int(getattr(args, "surface_knn_chunk", 1024)),
            radius=self.radius,
        )

        # --- V0 Transolver physics core ---
        self.blocks = nn.ModuleList(
            [
                Transolver_block(
                    num_heads=args.n_heads,
                    hidden_dim=hidden_dim,
                    dropout=args.dropout,
                    act=args.act,
                    mlp_ratio=args.mlp_ratio,
                    out_dim=self.state_dim,
                    slice_num=args.slice_num,
                    last_layer=False,
                    geotype=args.geotype,
                    shapelist=args.shapelist,
                )
                for _ in range(int(args.n_layers))
            ]
        )
        self.placeholder = nn.Parameter(torch.rand(hidden_dim) / hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, self.state_dim)

        self.apply(self._init_weights)
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.boundary_proj.weight)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def embed_stem(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
    ) -> torch.Tensor:
        """V0 three input heads summed into the 512-d pre-activation."""
        base_input = torch.cat((query_xyz, static_fx), dim=-1)
        base_linear = self.preprocess.linear_pre[0]
        preactivation = base_linear(base_input)
        preactivation = preactivation + self.state_proj(previous_state)
        preactivation = preactivation + self.boundary_proj(boundary_feat)
        return preactivation

    def predict_delta(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
        surface_link_id: torch.Tensor,
        surface_tri_id: torch.Tensor,
        surface_barycentric: torch.Tensor,
        surface_local_xyz: torch.Tensor,
        surface_local_normal: torch.Tensor,
        surface_xyz_world: torch.Tensor,
        surface_xyz_sim: torch.Tensor,
        surface_normal_world: torch.Tensor,
        surface_wall_velocity: torch.Tensor,
        surface_valid_mask: torch.Tensor,
        xyz_extent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        preactivation = self.embed_stem(query_xyz, static_fx, previous_state, boundary_feat)
        if surface_xyz_world.shape[1] > 0:
            valid = surface_valid_mask.bool()
            surface_latent = self.surface_encoder(
                surface_link_id,
                surface_tri_id,
                surface_barycentric,
                surface_local_xyz,
                surface_local_normal,
                surface_xyz_world,
                surface_xyz_sim,
                surface_normal_world,
                surface_wall_velocity,
                valid,
            )
            preactivation = preactivation + self.fusion(
                query_xyz,
                surface_xyz_world,
                surface_normal_world,
                surface_wall_velocity,
                valid,
                preactivation,
                surface_latent,
                xyz_extent,
            )
        # V0 trunk preprocessing, unchanged: GELU -> Linear(512, 256) + placeholder.
        hidden = self.preprocess.linear_post(self.preprocess.linear_pre[1](preactivation))
        hidden = hidden + self.placeholder[None, None, :]
        for block in self.blocks:
            if getattr(self.args, "checkpoint", False) and self.training:
                hidden = checkpoint.checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
        return self.output_proj(self.output_norm(hidden))

    def forward(
        self,
        query_xyz: torch.Tensor,
        static_fx: torch.Tensor,
        previous_state: torch.Tensor,
        boundary_feat: torch.Tensor,
        surface_link_id: torch.Tensor,
        surface_tri_id: torch.Tensor,
        surface_barycentric: torch.Tensor,
        surface_local_xyz: torch.Tensor,
        surface_local_normal: torch.Tensor,
        surface_xyz_world: torch.Tensor,
        surface_xyz_sim: torch.Tensor,
        surface_normal_world: torch.Tensor,
        surface_wall_velocity: torch.Tensor,
        surface_valid_mask: torch.Tensor,
        xyz_extent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance one step; previous_state must already be aligned to query_xyz."""
        delta = self.predict_delta(
            query_xyz,
            static_fx,
            previous_state,
            boundary_feat,
            surface_link_id,
            surface_tri_id,
            surface_barycentric,
            surface_local_xyz,
            surface_local_normal,
            surface_xyz_world,
            surface_xyz_sim,
            surface_normal_world,
            surface_wall_velocity,
            surface_valid_mask,
            xyz_extent,
        )
        return previous_state + delta
