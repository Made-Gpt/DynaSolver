"""WaterLily-ready official GAOT-3D builder and PyG packaging.

The official DrivAerNet GAOT-3D recipe uses a 64x64x32 latent token grid,
which is not practical for the 8192-point WaterLily transition task.  The
backbone structure and every vendor module are unchanged; only the
workspace-level configuration (latent grid, neighbor strategy, feature
attribute) is reduced/adapted and recorded in the run manifest.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_CONFIG = (
    ROOT
    / "vendor"
    / "gaot-3d"
    / "config"
    / "examples"
    / "drivaernet"
    / "pressure.yaml"
)


def _load_vendor():
    vendor_src = str(ROOT / "vendor" / "gaot-3d")
    if vendor_src not in sys.path:
        sys.path.insert(0, vendor_src)
    model_module = importlib.import_module("src.model.gaot_3d")
    magno_types = importlib.import_module("src.model.layers.magno")
    attn_types = importlib.import_module("src.model.layers.attn")
    return model_module, magno_types, attn_types


def build_waterlily_gaot3d(
    *,
    input_channels: int = 9,
    output_channels: int = 4,
    latent_tokens: tuple[int, int, int] = (16, 16, 16),
    k_neighbors: int = 16,
    radius: float = 0.08,
) -> Any:
    """Construct the official GAOT-3D backbone with WaterLily-scale config."""
    model_module, magno_types, attn_types = _load_vendor()
    config = OmegaConf.load(str(OFFICIAL_CONFIG))
    model_cfg = config.model
    args = model_cfg.args
    magno_config = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(magno_types.MAGNOConfig()), args.magno)
    )
    transformer_config = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(attn_types.TransformerConfig()), args.transformer
        )
    )
    # WaterLily/workspace overrides (recorded in the manifest; vendor modules
    # are unchanged).
    magno_config.precompute_edges = False
    magno_config.encoder_feature_attr = ["c"]
    magno_config.neighbor_strategy = "knn"
    magno_config.k_neighbors = int(k_neighbors)
    magno_config.gno_radius = float(radius)
    return model_module.GAOT3D(
        input_size=input_channels,
        output_size=output_channels,
        magno_config=magno_config,
        attn_config=transformer_config,
        latent_tokens=tuple(int(item) for item in latent_tokens),
        norm_domin=[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)],
    )


def gaot_pyg_batch(
    *,
    pos: torch.Tensor,
    features: torch.Tensor,
) -> Batch:
    """Build the one-sample PyG batch consumed by the official encoder."""
    graph = Data(pos=pos, c=features)
    graph.batch = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
    return Batch.from_data_list([graph])


def run_gaot_forward(
    model: Any,
    *,
    pos: torch.Tensor,
    features: torch.Tensor,
    query_pos: torch.Tensor,
) -> torch.Tensor:
    """Map the volume physical nodes to latent tokens and query arbitrary coords."""
    batch = gaot_pyg_batch(pos=pos, features=features)
    num_queries = int(query_pos.shape[0])
    query_batch_idx = torch.zeros(num_queries, dtype=torch.long, device=pos.device)
    prediction = model(
        batch,
        query_coord_pos=query_pos,
        query_coord_batch_idx=query_batch_idx,
    )
    return prediction


def run_gaot_forward_batched(
    model: Any,
    *,
    pos_list: list[torch.Tensor],
    features_list: list[torch.Tensor],
    query_list: list[torch.Tensor],
) -> torch.Tensor:
    """Batched ``run_gaot_forward``: one PyG batch holding B graphs.

    Each sample keeps its own graph (``Batch.from_data_list`` concatenates the
    node tensors and assigns ``batch`` indices), so nodes from different samples
    never mix - the result equals B separate forwards, just with a bigger GPU
    batch.
    """
    batch = Batch.from_data_list(
        [Data(pos=p, c=f) for p, f in zip(pos_list, features_list)]
    )
    n_samples = len(pos_list)
    n_queries = int(query_list[0].shape[0])
    query_pos = torch.cat(query_list, dim=0)
    query_batch_idx = torch.arange(
        n_samples, device=query_pos.device
    ).repeat_interleave(n_queries)
    prediction = model(
        batch,
        query_coord_pos=query_pos,
        query_coord_batch_idx=query_batch_idx,
    )
    return prediction.view(n_samples, n_queries, -1)
