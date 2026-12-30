"""V2: PBLO (Persistent Boundary-Conditioned Latent Operator).

PBLO restructures V1 in three places, following the V2 revision note:

1. the persistent surface bank is no longer only an adapter in front of the
   trunk -- it is encoded by its own branch (identity + local geometry + pose +
   wall velocity), propagated by a small Surface GNN on link/triangle
   adjacency and pooled into mesh-aware patches;
2. surface and volume meet exactly once, in a *sparse* boundary coupling whose
   result gates the 512-d volume stem; the local surface context and the patch
   context are then fed into the slice *assignment and value* of the
   physical-state core instead of only into the input embedding;
3. a global latent temporal path ``z_t -> z_(t+1)`` is conditioned on patch
   context, the known pose increment, the wall velocity and the wind id, and
   its decoding is merged back into the point feature before the structured
   velocity/pressure heads.

Data flow (see ``docs/PBLO_V2_ZH.md``)::

    surface -> stem -> GNN -> patches -------------------+
                                                         v
    volume  -> V0 three heads -> sparse boundary coupling -> slice core
                                                         |
                          z_t -> latent dynamics -> decode
                                                         v
                          H* = H_local + H_global + Decode(z_next)
                                                         v
                          Delta_v / Delta_p -> Y_hat(t+1) = Y(t) + DeltaY

Deliberate choices carried over from V0/V1: ``surface_state_raw`` never enters
forward, the residual heads are zero-initialised so an untrained model returns
``Y(t)`` exactly, the surface kNN never materialises an ``Nv x Ns`` matrix, and
the surface mask can be either the cache's CFD-hit mask or a purely geometric
mask.
"""

from __future__ import annotations

import hashlib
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

from multibaseline.transolver_backbone import MLP  # noqa: E402


BOUNDARY_EDGE_DIM = 10  # offset (3) + distance (1) + normal (3) + wall velocity (3)
SURFACE_EDGE_DIM = 13  # d_local_xyz (3) + d_local_normal (3) + d_barycentric (3) + distance (1) + d_wall (3)


def _segment_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Sum ``values [B,E,C]`` into ``[B,size,C]`` along ``index [E]``."""
    batch, _, channels = values.shape
    out = values.new_zeros((batch, size, channels))
    expand = index.view(1, -1, 1).expand(batch, -1, channels)
    return out.scatter_add_(1, expand, values)


class PersistentSurfaceStem(nn.Module):
    """Encode persistent material-point identity plus the current pose."""

    def __init__(self, hidden_dim: int, link_slots: int, link_dim: int = 32, tri_scale: float = 8192.0):
        super().__init__()
        self.link_slots = int(link_slots)
        self.tri_scale = float(tri_scale)
        self.link_embed = nn.Embedding(self.link_slots, int(link_dim))
        in_dim = int(link_dim) + 1 + 3 * 7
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
        top = int(link_id.max().item())
        if top >= self.link_slots:
            raise ValueError(
                f"surface link id {top} exceeds the {self.link_slots} link slots"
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
        return self.mlp(features) * valid_mask.unsqueeze(-1).to(features.dtype)


class SurfaceGraphCache:
    """Static within-link surface adjacency, keyed by the persistent bank.

    The bank identity (link / triangle / barycentric / link-local geometry) is
    constant across frames, so the edge list is built once per bank signature
    and reused for every sample and every robot in the batch.
    """

    def __init__(self, neighbours: int = 6):
        self.neighbours = int(neighbours)
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _signature(*tensors: torch.Tensor) -> str:
        digest = hashlib.sha1()
        for tensor in tensors:
            array = tensor.detach().to("cpu").contiguous().numpy()
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def __call__(
        self,
        link_id: torch.Tensor,
        tri_id: torch.Tensor,
        barycentric: torch.Tensor,
        local_xyz: torch.Tensor,
        local_normal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        signature = self._signature(link_id, tri_id, barycentric, local_xyz, local_normal)
        cached = self._cache.get(signature)
        if cached is not None:
            device = local_xyz.device
            return cached[0].to(device), cached[1].to(device)

        link = link_id.detach().to("cpu").numpy()
        points = local_xyz.detach().to("cpu").float()
        source: list[torch.Tensor] = []
        destination: list[torch.Tensor] = []
        for value in sorted(set(link.tolist())):
            members = torch.from_numpy((link == value).nonzero()[0])
            sub = points[members]
            count = members.numel()
            keep = min(self.neighbours + 1, count)
            distance = torch.cdist(sub, sub)
            neighbour = torch.topk(distance, keep, dim=-1, largest=False).indices
            source.append(members.repeat_interleave(keep))
            destination.append(members[neighbour.reshape(-1)])
        edge_index = torch.stack((torch.cat(source), torch.cat(destination)), dim=0).long()

        src, dst = edge_index[0], edge_index[1]
        edge_features = torch.cat(
            (
                local_xyz[src] - local_xyz[dst],
                local_normal[src] - local_normal[dst],
                barycentric[src] - barycentric[dst],
                (local_xyz[src] - local_xyz[dst]).norm(dim=-1, keepdim=True),
            ),
            dim=-1,
        ).detach()
        self._cache[signature] = (edge_index, edge_features)
        return edge_index.to(local_xyz.device), edge_features.to(local_xyz.device)


class SurfaceGNNLayer(nn.Module):
    """One local message-passing step on the persistent surface graph."""

    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        hidden: torch.Tensor,
        edge_index: torch.Tensor,
        static_edge: torch.Tensor,
        wall_velocity: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        dynamic_edge = wall_velocity[:, src] - wall_velocity[:, dst]
        edge = torch.cat((static_edge.unsqueeze(0).expand(hidden.shape[0], -1, -1), dynamic_edge), dim=-1)
        messages = self.message(torch.cat((hidden[:, src], edge), dim=-1))
        messages = messages * valid[:, src].unsqueeze(-1).to(messages.dtype)
        aggregated = _segment_sum(messages, dst, hidden.shape[1])
        updated = self.update(torch.cat((hidden, aggregated), dim=-1))
        return self.norm(hidden + updated) * valid.unsqueeze(-1).to(hidden.dtype)


class MeshPatchPool(nn.Module):
    """Mean-pool persistent surface points into mesh-aware patches.

    The assignment is a fixed, frame-independent grouping: points are ordered by
    ``(link_id, tri_id)`` and cut into equally sized patches, so a patch never
    hops between links and keeps the same material points over time.
    """

    def __init__(self, patch_count: int):
        super().__init__()
        self.patch_count = int(patch_count)
        self._cache: dict[str, torch.Tensor] = {}

    @staticmethod
    def _signature(link_id: torch.Tensor, tri_id: torch.Tensor) -> str:
        digest = hashlib.sha1()
        for tensor in (link_id, tri_id):
            array = tensor.detach().to("cpu").contiguous().numpy()
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def assignment(self, link_id: torch.Tensor, tri_id: torch.Tensor) -> torch.Tensor:
        signature = self._signature(link_id, tri_id)
        cached = self._cache.get(signature)
        if cached is not None:
            return cached.to(link_id.device)
        import numpy as np

        link = link_id.detach().to("cpu").long().numpy()
        tri = tri_id.detach().to("cpu").long().numpy()
        order = np.lexsort((np.arange(link.size), tri, link))
        size = max(1, math.ceil(link.size / max(1, self.patch_count)))
        assignment = np.empty(link.size, dtype=np.int64)
        assignment[order] = np.arange(link.size, dtype=np.int64) // size
        tensor = torch.from_numpy(assignment).long()
        self._cache[signature] = tensor
        return tensor.to(link_id.device)

    def forward(self, hidden: torch.Tensor, assignment: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        count = int(assignment.max().item()) + 1
        weights = valid.unsqueeze(-1).to(hidden.dtype)
        pooled = hidden.new_zeros((hidden.shape[0], count, hidden.shape[-1]))
        index = assignment.view(1, -1, 1).expand(hidden.shape[0], -1, hidden.shape[-1])
        pooled.scatter_add_(1, index, hidden * weights)
        normaliser = hidden.new_zeros((hidden.shape[0], count, 1))
        normaliser.scatter_add_(1, assignment.view(1, -1, 1).expand(hidden.shape[0], -1, 1), weights)
        return pooled / normaliser.clamp_min(1.0)


class BoundaryCoupling(nn.Module):
    """Sparse surface -> volume coupling: the single place the branches meet.

    Each volume point attends to its ``k`` nearest surface points through an
    edge-conditioned key/value.  The attended message is gated before it is
    added to the 512-d volume stem, and is also returned as the per-point local
    surface context used later by the slice assignment.
    """

    def __init__(
        self,
        stem_dim: int,
        context_dim: int,
        heads: int,
        knn: int,
        *,
        dropout: float = 0.0,
        chunk: int = 1024,
        radius: float = 0.0,
    ):
        super().__init__()
        if stem_dim % heads:
            raise ValueError("stem_dim must be divisible by heads")
        self.stem_dim = int(stem_dim)
        self.heads = int(heads)
        self.dim_head = self.stem_dim // self.heads
        self.knn = int(knn)
        self.chunk = int(chunk)
        self.radius = float(radius)
        self.query = nn.Linear(self.stem_dim, self.stem_dim, bias=False)
        self.key = nn.Linear(self.stem_dim, self.stem_dim, bias=False)
        self.value = nn.Linear(self.stem_dim, self.stem_dim, bias=False)
        self.surface_proj = nn.Linear(context_dim, self.stem_dim, bias=False)
        self.edge = nn.Sequential(
            nn.Linear(BOUNDARY_EDGE_DIM, self.stem_dim),
            nn.GELU(),
            nn.Linear(self.stem_dim, self.stem_dim),
        )
        self.out = nn.Linear(self.stem_dim, self.stem_dim, bias=False)
        self.gate = nn.Linear(self.stem_dim * 2, self.stem_dim)
        self.local_context = nn.Linear(self.stem_dim, context_dim)
        self.dropout = nn.Dropout(float(dropout))

    def _neighbour_index(self, volume_xyz: torch.Tensor, surface_xyz: torch.Tensor) -> torch.Tensor:
        batch, volume_points, _ = volume_xyz.shape
        k = min(self.knn, surface_xyz.shape[1])
        index = volume_xyz.new_empty((batch, volume_points, k), dtype=torch.long)
        for start in range(0, volume_points, self.chunk):
            stop = min(start + self.chunk, volume_points)
            distance = torch.cdist(volume_xyz[:, start:stop], surface_xyz)
            index[:, start:stop] = torch.topk(distance, k, dim=-1, largest=False).indices
        return index

    @staticmethod
    def _gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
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
        patch_latent: torch.Tensor,
        patch_index: torch.Tensor,
        volume_latent: torch.Tensor,
        surface_latent: torch.Tensor,
        extent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, volume_points, _ = volume_latent.shape
        index = self._neighbour_index(volume_xyz, surface_xyz)
        neighbour_xyz = self._gather(surface_xyz, index)
        neighbour_normal = self._gather(surface_normal, index)
        neighbour_wall = self._gather(surface_wall_velocity, index)
        neighbour_valid = self._gather(surface_valid.unsqueeze(-1), index).squeeze(-1) > 0.5
        neighbour_latent = self._gather(surface_latent, index)
        neighbour_latent = self.surface_proj(neighbour_latent)

        offset = volume_xyz.unsqueeze(2) - neighbour_xyz
        if self.radius > 0.0:
            if extent is None:
                raise ValueError("a boundary radius gate needs the per-axis domain extent")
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
        logits = torch.where(has_neighbour[:, :, None, None], logits, torch.zeros_like(logits))
        weights = self.dropout(logits.softmax(dim=2))

        attended = (weights.unsqueeze(-1) * value).sum(dim=2).reshape(batch, volume_points, self.stem_dim)
        attended = self.out(attended) * has_neighbour.unsqueeze(-1).to(attended.dtype)

        gate = torch.sigmoid(self.gate(torch.cat((volume_latent, attended), dim=-1)))
        local_latent = volume_latent + gate * attended

        local_context = self.local_context(attended)
        nearest_patch = patch_index[index[:, :, 0]]
        patch_context = patch_latent.gather(
            1, nearest_patch.unsqueeze(-1).expand(-1, -1, patch_latent.shape[-1])
        )
        patch_context = patch_context * has_neighbour.unsqueeze(-1).to(patch_context.dtype)
        return local_latent, local_context, patch_context, index


class SurfaceConditionedSliceBlock(nn.Module):
    """Transolver-style slice block whose assignment *and* value see surface context."""

    def __init__(self, dim: int, heads: int, slice_num: int, *, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = int(heads)
        self.dim_head = dim // self.heads
        self.slice_num = int(slice_num)
        self.scale = self.dim_head ** -0.5
        self.temperature = nn.Parameter(torch.ones(1, self.heads, 1, 1) * 0.5)
        self.in_project_x = nn.Linear(dim * 3, dim)
        self.in_project_slice = nn.Linear(self.dim_head, self.slice_num)
        self.in_project_fx = nn.Linear(dim * 2, dim)
        nn.init.orthogonal_(self.in_project_slice.weight)
        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(float(dropout)))

    def forward(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        geometry: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, points, dim = hidden.shape
        heads, dim_head = self.heads, self.dim_head
        residual = torch.cat((hidden, context, geometry), dim=-1)
        x_mid = self.in_project_x(residual).reshape(batch, points, heads, dim_head).permute(0, 2, 1, 3)
        slice_weights = (self.in_project_slice(x_mid) / self.temperature).softmax(dim=2)

        value = torch.cat((hidden, context), dim=-1)
        fx_mid = self.in_project_fx(value).reshape(batch, points, heads, dim_head).permute(0, 2, 1, 3)
        normaliser = slice_weights.sum(dim=2).clamp_min(1.0e-5)
        tokens = torch.einsum("bhnm,bhnd->bhmd", slice_weights, fx_mid) / normaliser.unsqueeze(-1)

        query, key, val = self.to_q(tokens), self.to_k(tokens), self.to_v(tokens)
        attention = (query @ key.transpose(-1, -2) * self.scale).softmax(dim=-1)
        tokens_out = attention @ val

        desliced = torch.einsum("bhnm,bhmd->bnhd", slice_weights, tokens_out).reshape(batch, points, dim)
        flat_tokens = tokens_out.permute(0, 2, 1, 3).reshape(batch, self.slice_num, dim)
        return hidden + self.out(desliced), flat_tokens


class GlobalLatentDynamics(nn.Module):
    """``z_(t+1) = TemporalTransformer(z_t, patch, pose, wall velocity, wind)``."""

    def __init__(self, dim: int, heads: int, layers: int = 2, *, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
        self.mix = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm_self = nn.LayerNorm(dim)
        self.norm_cross = nn.LayerNorm(dim)
        self.norm_mix = nn.LayerNorm(dim)
        self.pose = nn.Sequential(nn.Linear(12, dim), nn.GELU(), nn.Linear(dim, dim))
        self.wind = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.wall = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = int(layers)

    def forward(
        self,
        latent: torch.Tensor,
        patch_latent: torch.Tensor,
        pose_increment: torch.Tensor,
        wall_velocity: torch.Tensor,
        wind_condition: torch.Tensor,
    ) -> torch.Tensor:
        condition = torch.cat(
            (
                patch_latent,
                self.pose(pose_increment).unsqueeze(1),
                self.wall(wall_velocity).unsqueeze(1),
                self.wind(wind_condition).unsqueeze(1),
            ),
            dim=1,
        )
        state = latent
        for _ in range(self.layers):
            attended, _ = self.self_attn(state, state, state, need_weights=False)
            state = self.norm_self(state + attended)
            attended, _ = self.cross_attn(state, condition, condition, need_weights=False)
            state = self.norm_cross(state + attended)
            state = self.norm_mix(state + self.mix(state))
        return state


class Model(nn.Module):
    """PBLO operator for one-step moving-boundary volume prediction."""

    requires_surface_branch = True

    def __init__(self, args):
        super().__init__()
        if args.geotype != "unstructured":
            raise ValueError("PBLO requires unstructured point sets")
        if args.space_dim != 3 or int(args.fun_dim) != 11:
            raise ValueError("PBLO requires space_dim == 3 and fun_dim == 11")
        if int(args.state_dim) <= 0 or int(args.boundary_dim) <= 0:
            raise ValueError("state_dim and boundary_dim must be positive")

        self.__name__ = "PersistentBoundaryLatentOperator"
        self.args = args
        self.state_dim = int(args.state_dim)
        self.fun_dim = int(args.fun_dim)
        self.boundary_dim = int(args.boundary_dim)
        hidden_dim = int(args.n_hidden)
        self.hidden_dim = hidden_dim
        stem_dim = hidden_dim * 2
        self.link_slots = int(getattr(args, "surface_link_slots", 64))
        self.link_dim = int(getattr(args, "surface_link_dim", 32))
        self.surface_knn = int(getattr(args, "surface_knn", 8))
        self.radius = float(getattr(args, "surface_radius", 0.0))
        self.patch_count = int(getattr(args, "surface_patch_count", 512))
        self.gnn_layers = int(getattr(args, "surface_gnn_layers", 2))
        self.gnn_neighbours = int(getattr(args, "surface_gnn_neighbours", 6))
        self.slice_nums = [int(item) for item in getattr(args, "pblo_slice_nums", (128, 64, 32))]
        self.latent_layers = int(getattr(args, "pblo_latent_layers", 2))

        # --- V0 volume branch: three independent input heads -> 512-d stem ---
        self.preprocess = MLP(
            self.fun_dim + args.space_dim, stem_dim, hidden_dim, n_layers=0, res=False, act=args.act
        )
        self.state_proj = nn.Linear(self.state_dim, stem_dim, bias=False)
        self.boundary_proj = nn.Linear(self.boundary_dim, stem_dim, bias=False)
        self.geometry_proj = nn.Linear(self.fun_dim + args.space_dim, hidden_dim)

        # --- persistent surface branch ---
        self.surface_stem = PersistentSurfaceStem(hidden_dim, self.link_slots, self.link_dim)
        self.surface_norm = nn.LayerNorm(hidden_dim)
        self.surface_gnn = nn.ModuleList(
            [SurfaceGNNLayer(hidden_dim, SURFACE_EDGE_DIM) for _ in range(self.gnn_layers)]
        )
        self.surface_graph = SurfaceGraphCache(self.gnn_neighbours)
        self.patch_pool = MeshPatchPool(self.patch_count)

        # --- boundary coupling (the single junction) ---
        self.coupling = BoundaryCoupling(
            stem_dim,
            hidden_dim,
            int(args.n_heads),
            self.surface_knn,
            dropout=float(args.dropout),
            chunk=int(getattr(args, "surface_knn_chunk", 1024)),
            radius=self.radius,
        )

        # --- surface-conditioned multiscale physical-state core ---
        self.core = nn.ModuleList(
            [
                SurfaceConditionedSliceBlock(hidden_dim, int(args.n_heads), slice_num)
                for slice_num in self.slice_nums
            ]
        )
        self.post_core = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # --- global latent temporal path and structured decoder ---
        token_dim = self.slice_nums[-1]
        self.token_proj = nn.Linear(hidden_dim, hidden_dim)
        self.token_position = nn.Parameter(torch.zeros(1, token_dim, hidden_dim))
        self.latent_dynamics = GlobalLatentDynamics(
            hidden_dim, int(args.n_heads), self.latent_layers, dropout=float(args.dropout)
        )
        self.latent_decode = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 3)
        )
        self.pressure_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

        self.apply(self._init_weights)
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.boundary_proj.weight)
        nn.init.trunc_normal_(self.token_position, std=0.02)
        for head in (self.velocity_head[-1], self.pressure_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_input = torch.cat((query_xyz, static_fx), dim=-1)
        preactivation = self.preprocess.linear_pre[0](base_input)
        preactivation = preactivation + self.state_proj(previous_state)
        preactivation = preactivation + self.boundary_proj(boundary_feat)
        return preactivation, self.geometry_proj(base_input)

    def _surface_branch(
        self,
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
    ):
        valid = surface_valid_mask.bool()
        # The persistent bank identity is shared by every row of a batch (the
        # trainer advances one sample at a time and accumulates gradients), so
        # the static surface graph and the patch grouping are built from the
        # first row.  Mixed-robot batches would silently reuse G1 adjacency for
        # H1 points, so that case is rejected explicitly.
        if surface_link_id.shape[0] > 1:
            uniform = (
                bool((surface_link_id == surface_link_id[:1]).all())
                and bool((surface_tri_id == surface_tri_id[:1]).all())
                and bool(torch.allclose(surface_local_xyz, surface_local_xyz[:1]))
            )
            if not uniform:
                raise ValueError(
                    "a PBLO batch must share one persistent surface bank; "
                    "run per-sample forward passes instead of mixing robots"
                )
        identity_link = surface_link_id[0]
        identity_tri = surface_tri_id[0]
        identity_barycentric = surface_barycentric[0]
        identity_local_xyz = surface_local_xyz[0]
        identity_local_normal = surface_local_normal[0]
        hidden = self.surface_stem(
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
        hidden = self.surface_norm(hidden)
        edge_index, static_edge = self.surface_graph(
            identity_link,
            identity_tri,
            identity_barycentric,
            identity_local_xyz,
            identity_local_normal,
        )
        for layer in self.surface_gnn:
            hidden = layer(hidden, edge_index, static_edge, surface_wall_velocity, valid)
        patch_index = self.patch_pool.assignment(identity_link, identity_tri)
        patch_latent = self.patch_pool(hidden, patch_index, valid)
        return hidden, patch_latent, patch_index, valid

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
        pose_increment: torch.Tensor,
        wind_condition: torch.Tensor,
        xyz_extent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        preactivation, geometry = self.embed_stem(query_xyz, static_fx, previous_state, boundary_feat)
        has_surface = surface_xyz_world.shape[1] > 0
        if has_surface:
            surface_latent, patch_latent, patch_index, valid = self._surface_branch(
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
            )
            preactivation, local_context, patch_context, _ = self.coupling(
                query_xyz,
                surface_xyz_world,
                surface_normal_world,
                surface_wall_velocity,
                valid,
                patch_latent,
                patch_index,
                preactivation,
                surface_latent,
                xyz_extent,
            )
            context = local_context + patch_context
            pooled_wall = (surface_wall_velocity * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            context = torch.zeros_like(geometry)
            patch_latent = geometry.new_zeros((geometry.shape[0], 1, self.hidden_dim))
            pooled_wall = geometry.new_zeros((geometry.shape[0], 3))

        hidden = self.preprocess.linear_post(self.preprocess.linear_pre[1](preactivation))
        tokens = None
        for block in self.core:
            if getattr(self.args, "checkpoint", False) and self.training:
                hidden, tokens = checkpoint.checkpoint(
                    block, hidden, context, geometry, use_reentrant=False
                )
            else:
                hidden, tokens = block(hidden, context, geometry)
        hidden = hidden + self.post_core(hidden)

        latent = self.token_proj(tokens) + self.token_position
        latent = self.latent_dynamics(
            latent, patch_latent, pose_increment.to(hidden.dtype), pooled_wall, wind_condition.to(hidden.dtype)
        )
        decoded = self.latent_decode(latent.mean(dim=1))
        hidden = hidden + decoded.unsqueeze(1)

        velocity = self.velocity_head(hidden)
        pressure = self.pressure_head(hidden)
        return torch.cat((velocity, pressure), dim=-1)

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
        pose_increment: torch.Tensor,
        wind_condition: torch.Tensor,
        xyz_extent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance one step; ``previous_state`` must already be aligned to ``query_xyz``."""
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
            pose_increment,
            wind_condition,
            xyz_extent,
        )
        return previous_state + delta
