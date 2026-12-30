"""Official EAGLE / GraphViT mesh transformer on the WaterLily persistent lattice.

Upstream: ``vendor/eagle_mesh_transformer`` -- the released code of Janny et al.,
*EAGLE: Large-Scale Learning of Turbulent Fluid Dynamics with Mesh Transformers*
(ICLR 2023, ``github.com/eagle-dataset/EagleMeshTransformer``, MIT).  The model the
community calls **GraphViT** is ``Models/graphViT.py::GraphViT``: 4 GNN blocks on
the mesh, pooling to a coarse cluster graph, 4 self-attention blocks there, and a
GNN decoder back to the nodes.  Its output is already a residual
(``next_state = state_hat[-1] + next_output``) and it re-injects ground truth at
wall / input / disabled nodes at every step, exactly as the official protocol.

Adaptations, all documented and minimal:

1. **2-D -> 3-D.**  Three ``repeat(1, 1, 2)`` calls hard-coded the coordinate
   dimension; they now read ``mesh_pos.shape[-1]`` (identical for 2-D).  The
   official positional encoder already takes 3 coordinates (``pos_start=-3``).
2. **Input contract.**  The released model consumes ``state(4) + node_type(9 one-hot)``.
   Every other arm in this suite receives the same 16 channels
   (``state(4) + static_fx(11) + node_type(1)``), so GraphViT is fed
   ``state(4) + one-hot(9) + static_fx(11)`` and its node encoder is widened from
   13 to 24 inputs.  Without this the baseline would be starved of wind direction,
   sdf and surface normals that all its competitors see.
3. **Clusters.**  EAGLE ships per-trajectory clusters.  Our lattice is identical in
   every frame, so the official clustering (k-means + balanced assignment,
   ``clusterize_eagle.py``) is run **once** and cached under ``metadata/graphs``.
4. **Window.**  The official training window is 6 autoregressive frames; every arm
   here is scored one-step, so the window is 2 and the previous frame is passed
   twice -- this satisfies the model's ``for t in range(1, T)`` contract *without*
   leaking the target into its boundary re-injection (with the official window the
   re-injected values are the ground-truth next frame).

``torch_scatter`` is the model's only non-torch dependency; ``scatter_sum`` is used
three times, always as a sum over the node axis with a repeated index, which is
exactly ``Tensor.index_add_``.  A shim is installed when the package is missing so
the vendored file stays byte-identical apart from the 3-line 2-D->3-D fix.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .lattice import DEFAULT_GRID, assert_lattice_axis_order
from .official_backends import VENDOR

EAGLE_VENDOR = VENDOR / "eagle_mesh_transformer"
GRAPH_CACHE = (
    Path(__file__).resolve().parents[2]
    / "metadata"
    / "graphs"
    / "waterlily18_grid18_n11664_graphvit_k6_c32_v3.npz"
)
#: EAGLE's node classes (``Models/graphViT.py``); the one-hot has 9 slots.
NODE_NORMAL, NODE_DISABLE, NODE_WALL = 0, 2, 6
NODE_CLASSES = 9
#: official defaults (``train_graphvit.py``)
DEFAULT_W_SIZE, DEFAULT_N_ATTENTION, DEFAULT_NB_GN, DEFAULT_N_HEADS = 512, 4, 4, 4
DEFAULT_K, DEFAULT_CLUSTERS = 6, 32


def _install_torch_scatter_shim() -> None:
    """Provide ``torch_scatter.scatter_sum`` when the package is unavailable."""
    try:
        import torch_scatter  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    module = types.ModuleType("torch_scatter")

    def scatter_sum(src, index, dim=-2, dim_size=None, out=None, **_kwargs):
        """Sum ``src`` into a zero tensor at ``index`` along ``dim``.

        ``torch_scatter.scatter_sum`` infers the output length from the largest
        index, and tolerates an index that repeats a value over the channel axis
        (which is exactly how the vendored model calls it).  ``scatter_add_`` is
        the equivalent primitive that accepts batched indices.
        """
        size = int(dim_size) if dim_size is not None else int(index.max()) + 1
        idx = index
        if tuple(idx.shape) == tuple(src.shape):
            idx = idx[..., 0]  # [B, E, C] -> [B, E]
        if idx.dim() == src.dim() - 1:
            idx = idx.unsqueeze(-1).expand_as(src)
        shape = list(src.shape)
        shape[dim] = size
        result = torch.zeros(shape, dtype=src.dtype, device=src.device)
        result.scatter_add_(dim, idx.to(torch.long), src)
        return result

    module.scatter_sum = scatter_sum
    sys.modules["torch_scatter"] = module


def _load_official_graphvit():
    _install_torch_scatter_shim()
    root = str(EAGLE_VENDOR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from Models.graphViT import GraphViT  # noqa: PLC0415

    return GraphViT


def _kmeans(points: np.ndarray, k: int, iterations: int = 300, seed: int = 0) -> np.ndarray:
    """The official ``clusterize_eagle.py`` k-means (centres initialised from the
    first k points, squared-distance assignment, early stop on stable labels)."""
    centres = points[:k].copy()
    labels = np.zeros(len(points), dtype=np.int64)
    for _ in range(iterations):
        distances = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        new_labels = distances.argmin(1)
        counts = np.bincount(new_labels, minlength=k)
        new_centres = centres.copy()
        for index in range(k):
            if counts[index]:
                new_centres[index] = points[new_labels == index].mean(0)
        shift = ((new_centres - centres) ** 2).sum(-1).max()
        centres, stable = new_centres, np.array_equal(new_labels, labels)
        labels = new_labels
        if stable or shift < 1e-6:
            break
    return centres


def _balanced_assignment(points: np.ndarray, centres: np.ndarray, max_size: int) -> np.ndarray:
    """The official balanced assignment: walk points from the most 'decisive' one
    (largest gap between nearest and farthest centre) and give each the closest
    cluster that still has room."""
    distances = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    order = np.argsort(distances.min(1) - distances.max(1))
    preference = distances.argsort(1)
    sizes = np.zeros(len(centres), dtype=np.int64)
    labels = np.zeros(len(points), dtype=np.int64)
    for index in order:
        slot = 0
        while sizes[preference[index, slot]] >= max_size:
            slot += 1
        chosen = preference[index, slot]
        labels[index] = chosen
        sizes[chosen] += 1
    return labels, sizes


def build_lattice_graph(
    grid: tuple[int, int, int] = DEFAULT_GRID,
    *,
    k: int = DEFAULT_K,
    n_cluster: int = DEFAULT_CLUSTERS,
    cache: Path = GRAPH_CACHE,
) -> dict:
    """k-NN edges + EAGLE-style clusters for the fixed lattice (cached to disk).

    Shape conventions are taken from the official ``Dataloader/eagle.py``:
    ``cluster`` is ``[C, K]`` -- for each of the ``C`` clusters the list of its
    node indices, padded with ``-1`` to the largest cluster -- and ``cluster_mask``
    marks the valid slots.  The official ``collate`` also appends one *ghost* node
    per graph and rewrites ``-1`` to its index so that every padded slot points at
    a real row; we do the same (the ghost row is zero, and a self-loop edge is
    added so the GNN's scatter sees ``N + 1`` rows).
    """
    expected_nodes = int(np.prod(grid))
    cache_file = cache
    if cache.is_file():
        with np.load(cache) as data:
            cached = {name: data[name] for name in data.files}
        if int(cached.get("nodes", -1)) == expected_nodes:
            return cached
        # Cache was built for a different lattice: use a grid-specific file.
        cache_file = cache.with_name(
            f"{cache.stem}_grid{grid[0]}x{grid[1]}x{grid[2]}_n{expected_nodes}.npz"
        )
        if cache_file.is_file():
            with np.load(cache_file) as data:
                return {name: data[name] for name in data.files}
    from scipy.spatial import cKDTree

    axes = [np.linspace(0.0, 1.0, size) for size in grid]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    nodes = len(mesh)
    _, neighbours = cKDTree(mesh).query(mesh, k=k + 1, workers=1)
    neighbours = np.asarray(neighbours)[:, 1:]
    source = np.repeat(np.arange(nodes, dtype=np.int64), k)
    target = neighbours.reshape(-1).astype(np.int64)
    # official layout: edges is [E, 2] with (sender, receiver) in the LAST axis
    # (Dataloader/eagle.py uses ``edges.shape[-2]`` as the edge count)
    edges = np.stack(
        (np.concatenate((source, target)), np.concatenate((target, source))), axis=-1
    ).astype(np.int64)

    centres = _kmeans(mesh, n_cluster)
    labels, sizes = _balanced_assignment(mesh, centres, max(1, -(-nodes // n_cluster)))
    assert sizes.min() > 0, "every cluster must be non-empty for the fixed lattice"
    width = int(sizes.max())
    clusters = np.full((n_cluster, width), -1, dtype=np.int64)
    cursor = np.zeros(n_cluster, dtype=np.int64)
    for node, label in enumerate(labels):
        clusters[label, cursor[label]] = node
        cursor[label] += 1
    clusters_mask = (clusters >= 0).astype(np.int64)
    clusters[clusters < 0] = nodes  # ghost node index, exactly like the official collate

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_file, edges=edges, clusters=clusters, clusters_mask=clusters_mask, nodes=nodes
    )
    return {
        "edges": edges,
        "clusters": clusters,
        "clusters_mask": clusters_mask,
        "nodes": nodes,
    }


class WaterLilyGraphViT(nn.Module):
    """EAGLE's GraphViT consuming the same 16-channel query-family contract."""

    name = "graphvit"

    def __init__(
        self,
        *,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        input_channels: int = 16,
        state_dim: int = 4,
        static_dim: int = 11,
        output_dim: int = 4,
        n_cluster: int = DEFAULT_CLUSTERS,
        knn: int = DEFAULT_K,
        window: int = 2,
        w_size: int = DEFAULT_W_SIZE,
        n_attention: int = DEFAULT_N_ATTENTION,
        nb_gn: int = DEFAULT_NB_GN,
        n_heads: int = DEFAULT_N_HEADS,
        num_workers_assertions: bool = True,
    ) -> None:
        super().__init__()
        self.grid = tuple(int(v) for v in grid)
        self.input_channels = int(input_channels)
        self.state_dim = int(state_dim)
        self.static_dim = int(static_dim)
        self.output_dim = int(output_dim)
        self.window = max(2, int(window))
        self.model_name = "graphvit"
        self.mesh_shape = self.grid
        self._checked = not bool(num_workers_assertions)
        graph = build_lattice_graph(self.grid, k=int(knn), n_cluster=int(n_cluster))
        self.register_buffer("edges", torch.from_numpy(graph["edges"]), persistent=False)
        self.register_buffer(
            "clusters", torch.from_numpy(graph["clusters"].astype(np.int64)), persistent=False
        )
        self.register_buffer(
            "clusters_mask",
            torch.from_numpy(graph["clusters_mask"].astype(np.int64)),
            persistent=False,
        )
        self.points = int(graph["nodes"])
        self.n_cluster = int(n_cluster)
        graph_vit = _load_official_graphvit()
        self.backbone = graph_vit(
            state_size=self.state_dim,
            w_size=int(w_size),
            n_attention=int(n_attention),
            nb_gn=int(nb_gn),
            n_heads=int(n_heads),
        )
        # widen the node encoder from state(4)+onehot(9) to + static_fx(11)
        from Models.base import MLP  # noqa: PLC0415

        self.backbone.encoder.encoder_node = MLP(
            input_size=self.state_dim + NODE_CLASSES + self.static_dim,
            output_size=128,
            n_hidden=1,
            layer_norm=False,
        )

    # ------------------------------------------------------------------ helpers
    def _node_classes(self, features: torch.Tensor) -> torch.Tensor:
        """one-hot(9) from the flag channel: surface -> WALL, solid -> DISABLE."""
        flag = features[..., self.state_dim + self.static_dim]  # node_type == 1 for volume
        is_solid = features[..., self.state_dim + 3] < -0.5  # static_fx[:,3] = sdf proxy (binary +-1)
        classes = torch.full_like(flag, NODE_NORMAL)
        classes = torch.where(flag < 0.5, torch.full_like(flag, NODE_WALL), classes)
        classes = torch.where(is_solid, torch.full_like(flag, NODE_DISABLE), classes)
        return torch.nn.functional.one_hot(
            classes.to(torch.long), num_classes=NODE_CLASSES
        ).to(features.dtype)

    def forward(
        self,
        query_xyz: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        if features is None or query_xyz is None:
            raise ValueError("GraphViT needs both coordinates and features")
        squeeze = features.ndim == 2
        fx = features.unsqueeze(0) if squeeze else features
        xyz = query_xyz.unsqueeze(0) if query_xyz.ndim == 2 else query_xyz
        batch, points, channels = fx.shape
        if channels != self.input_channels:
            raise ValueError(f"expected {self.input_channels} channels, got {channels}")
        if points != int(np.prod(self.grid)):
            raise ValueError(f"expected {int(np.prod(self.grid))} points, got {points}")
        if not self._checked:
            assert_lattice_axis_order(fx, self.grid)
            self._checked = True

        state = fx[..., : self.state_dim]
        static = fx[..., self.state_dim : self.state_dim + self.static_dim]
        ones = self._node_classes(fx)
        batch_size = batch
        zeros = lambda n: torch.zeros(  # noqa: E731
            batch_size, 1, n, dtype=fx.dtype, device=fx.device
        )
        # official collate: one ghost node per graph, node_type filled with 2s
        ones = torch.cat((ones, torch.full_like(zeros(ones.shape[-1]), 2.0)), dim=1)
        static = torch.cat((static, zeros(static.shape[-1])), dim=1)
        state = torch.cat((state, zeros(self.state_dim)), dim=1)
        xyz = torch.cat((xyz, zeros(3)), dim=1)
        node_feat = torch.cat((ones, static), dim=-1)
        edges = torch.cat(
            (
                self.edges,
                torch.full((1, 2), self.points, dtype=self.edges.dtype, device=fx.device),
            ),
            dim=0,
        )

        time = self.window
        mesh_pos = xyz.unsqueeze(1).repeat(1, time, 1, 1).contiguous()
        state_w = state.unsqueeze(1).repeat(1, time, 1, 1).contiguous()
        type_w = node_feat.unsqueeze(1).repeat(1, time, 1, 1).contiguous()
        edges_w = edges.unsqueeze(0).unsqueeze(0).repeat(batch, time, 1, 1).contiguous()
        clusters = self.clusters.unsqueeze(0).unsqueeze(0).repeat(batch, time, 1, 1).contiguous()
        clusters_mask = (
            self.clusters_mask.unsqueeze(0).unsqueeze(0).repeat(batch, time, 1, 1).contiguous()
        )

        velocity_hat, _output_hat, _target = self.backbone(
            mesh_pos, edges_w, state_w, type_w, clusters, clusters_mask
        )
        velocity_hat = velocity_hat[:, -1, : self.points]
        return velocity_hat[0] if squeeze else velocity_hat


def build_official_graphvit_waterlily(**overrides) -> nn.Module:
    """EAGLE GraphViT sized for our 18x18x36 lattice (official residual output)."""
    kwargs = {
        "grid": DEFAULT_GRID,
        "input_channels": 16,
        "output_dim": 4,
        "n_cluster": DEFAULT_CLUSTERS,
    }
    kwargs.update(overrides)
    return WaterLilyGraphViT(**kwargs)
