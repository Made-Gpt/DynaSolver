from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree


def knn_edges(points: np.ndarray, k: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if not 1 <= k < len(points):
        raise ValueError(f"invalid k={k} for {len(points)} points")
    _, neighbors = cKDTree(points).query(points, k=k + 1)
    source = neighbors[:, 1:].reshape(-1)
    target = np.repeat(np.arange(len(points), dtype=np.int64), k)
    return np.stack((source, target), axis=0).astype(np.int64)


def _symmetric_adjacency(edges: np.ndarray, size: int) -> sparse.csr_matrix:
    adjacency = sparse.csr_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(size, size))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def _bi_stride_indices(adjacency: sparse.csr_matrix, points: np.ndarray) -> np.ndarray:
    _, labels = csgraph.connected_components(adjacency, directed=False)
    selected: list[int] = []
    for label in range(int(labels.max()) + 1):
        component = np.flatnonzero(labels == label)
        center = points[component].mean(axis=0)
        seed = int(component[np.argmin(np.linalg.norm(points[component] - center, axis=1))])
        distances = csgraph.shortest_path(adjacency, directed=False, indices=seed, unweighted=True)
        even = component[np.isfinite(distances[component]) & ((distances[component] % 2) == 0)]
        odd = component[np.isfinite(distances[component]) & ((distances[component] % 2) == 1)]
        keep = even if len(even) <= len(odd) or len(odd) == 0 else odd
        selected.extend(map(int, keep))
    result = np.asarray(sorted(set(selected)), dtype=np.int64)
    if result.size == 0 or result.size >= points.shape[0]:
        raise ValueError("bi-stride pooling did not reduce the graph")
    return result


def _two_hop_restricted_edges(adjacency: sparse.csr_matrix, selected: np.ndarray) -> np.ndarray:
    two_hop = (adjacency @ adjacency).tocsr()
    two_hop.setdiag(0)
    two_hop.eliminate_zeros()
    coarse = two_hop[selected][:, selected].tocoo()
    if coarse.nnz == 0:
        return knn_edges(np.arange(selected.size, dtype=np.float32)[:, None].repeat(3, axis=1), 1)
    return np.stack((coarse.row, coarse.col), axis=0).astype(np.int64)


def farthest_point_indices(points: np.ndarray, count: int) -> np.ndarray:
    if not 1 <= count < len(points):
        raise ValueError(f"invalid count={count}")
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(np.argmin(np.sum(points * points, axis=1)))
    nearest_square = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for index in range(1, count):
        selected[index] = int(np.argmax(nearest_square))
        distance = np.sum((points - points[selected[index]]) ** 2, axis=1)
        nearest_square = np.minimum(nearest_square, distance)
    return np.sort(selected)


@dataclass(frozen=True)
class GraphLevel:
    points: np.ndarray
    edges: np.ndarray
    parent: np.ndarray | None


@dataclass(frozen=True)
class GraphHierarchy:
    kind: str
    levels: tuple[GraphLevel, ...]

    @classmethod
    def build_bsms(cls, points: np.ndarray, *, k: int = 12, depth: int = 2) -> "GraphHierarchy":
        current_points = np.asarray(points, dtype=np.float32)
        current_edges = knn_edges(current_points, k)
        levels: list[GraphLevel] = []
        for _ in range(depth):
            adjacency = _symmetric_adjacency(current_edges, len(current_points))
            selected = _bi_stride_indices(adjacency, current_points)
            coarse_points = current_points[selected]
            parent = cKDTree(coarse_points).query(current_points, k=1)[1].astype(np.int64)
            levels.append(GraphLevel(points=current_points, edges=current_edges, parent=parent))
            current_edges = _two_hop_restricted_edges(adjacency, selected)
            current_points = coarse_points
        levels.append(GraphLevel(points=current_points, edges=current_edges, parent=None))
        return cls(kind="bsms", levels=tuple(levels))

    def save(self, path: str | Path) -> None:
        arrays: dict[str, np.ndarray] = {"kind": np.asarray(self.kind)}
        for index, level in enumerate(self.levels):
            arrays[f"points_{index}"] = level.points
            arrays[f"edges_{index}"] = level.edges
            if level.parent is not None:
                arrays[f"parent_{index}"] = level.parent
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "GraphHierarchy":
        payload = np.load(path)
        kind = str(payload["kind"])
        levels: list[GraphLevel] = []
        index = 0
        while f"points_{index}" in payload:
            levels.append(
                GraphLevel(
                    points=np.asarray(payload[f"points_{index}"], dtype=np.float32),
                    edges=np.asarray(payload[f"edges_{index}"], dtype=np.int64),
                    parent=np.asarray(payload[f"parent_{index}"], dtype=np.int64) if f"parent_{index}" in payload else None,
                )
            )
            index += 1
        return cls(kind=kind, levels=tuple(levels))


def bsms_for_manifest(manifest: str | Path, hierarchy_path: Path | None = None) -> GraphHierarchy:
    """Build the topology from the packed lattice or verify an explicit hierarchy."""
    import h5py

    from .contract import load_manifest

    record = load_manifest(manifest)["trajectories"][0]
    with h5py.File(record["hdf5_path"], "r") as handle:
        points = np.asarray(handle["query_xyz_normalized"], dtype=np.float32)
    if hierarchy_path is None:
        return GraphHierarchy.build_bsms(points, k=12, depth=2)
    hierarchy = GraphHierarchy.load(hierarchy_path)
    if not hierarchy.levels or not np.array_equal(hierarchy.levels[0].points, points):
        raise ValueError("BSMS hierarchy and manifest have different point coordinates or order")
    return hierarchy
