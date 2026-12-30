#!/usr/bin/env python3
"""Train query and grid baselines on the RoboCFD-4D point bank."""

from __future__ import annotations

import os

# Keep the per-process thread footprint minimal: on this shared, oversubscribed
# box a default OpenMP pool fails with "libgomp: Thread creation failed:
# Resource temporarily unavailable".  Must run before torch is imported.
for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from multibaseline.losses import balanced_relative_l2, weighted_mse  # noqa: E402
from multibaseline.perf import enable_fast_math, selection_indices  # noqa: E402
from multibaseline.rollout import (  # noqa: E402
    ROLLOUT_CSV_FIELDS,
    maybe_rollout_metrics,
    rollout_csv_row,
)
from multibaseline.normalization import StateNormalizer  # noqa: E402
from multibaseline.persistent_graph_dataset import (  # noqa: E402
    PersistentGraphDataset,
    iter_batches,
    resolve_selection_split,
    sample_stream,
)


# Query-family input contract (2026-09-19, option A).
#
# Current (16 ch): [previous_state(4), static_fx(11), node_type(1)] -- the same
# physics conditions every other baseline gets (state + geometry/wind + surface
# flag) with the whole boundary_feat block removed, as the baseline contract
# requires.
#
# Legacy (9 ch): [previous_state(4), static_fx[:,3:4](sdf), boundary[5:6], boundary[2:5]]
# kept so checkpoints trained before 2026-09-19 (gino / gaot3d / abupt) can still
# be evaluated: 4 of those channels came from the zeroed boundary block.
QUERY_FEATURE_DIM = 4 + 11 + 1
LEGACY_QUERY_FEATURE_DIM = 4 + 1 + 1 + 3

#: Official RealPDEBench DeepONet arms; ``_s4`` is the 4-channel state-only ablation.
DEEPONET_OFFICIAL_ARMS = (
    "deeponet",      # official: 16 channels, absolute output
    "deeponet_official_s4",   # ablation: state-only input
    "deeponet_official_res",  # ablation: documented residual output
)

#: Transolver arms.  ``transolver`` uses our (larger) configuration;
#: ``transolver_official_recipe`` is the fairness control: byte-identical network
#: code, but the hyperparameters every upstream experiment script ships
#: (``PDE-Solving-StandardBenchmark/exp_{ns,darcy,elas,pipe,plas,airfoil}.py``:
#: n_hidden=64, n_layers=3, n_heads=4, slice_num=32, mlp_ratio=1).
#: Upstream commit 75e0f67643806a81cd1d3f6adc88dd8c02416fe7.
TRANSOLVER_ARMS = (
    "transolver",
    "transolver_official_recipe",
)

#: Official neuraloperator FNO arms.
#: ``fno`` keeps the vendor's native absolute output; ``fno_res`` is the
#: documented residual ablation.
FNO_ARMS = (
    "fno",
    "fno_res",
)

#: Official RealPDEBench Unet3d arms (``unet_res`` is the residual ablation).
UNET_ARMS = (
    "unet",
    "unet_res",
)

#: Official GNOT (thu-ml/GNOT, ICML 2023); ``_res`` is the residual ablation.
GNOT_ARMS = (
    "gnot",
    "gnot_res",
)

#: Official P3D (tum-pbs/P3D, ICLR 2026); ``_res`` is the residual ablation.
P3D_ARMS = (
    "p3d",
    "p3d_res",
)

#: Official RealPDEBench multiwavelet transformer (MWT3d); ``_res`` is the ablation.
MWT_ARMS = (
    "mwt",
    "mwt_res",
)

#: neuraloperator UNO (U-shaped Neural Operator, ICML 2022) -- the modern U-Net.
UNO_ARMS = ("uno",)

#: RealPDEBench CNO3d (Convolutional Neural Operator, 2023).
CNO_ARMS = ("cno",)

#: EAGLE / GraphViT mesh transformer (ICLR 2023), official residual output.
GRAPHVIT_ARMS = ("graphvit",)

#: DilResNet, the dilated-residual turbulence baseline (Stachenfeld et al.,
#: ICLR 2022; see src/multibaseline/dilresnet_adapter.py for provenance).
DILRESNET_ARMS = ("dilresnet",)

#: Graph Attention Network (Velickovic et al., ICLR 2018) over the 6-NN lattice.
GAT_ARMS = ("gat",)

#: Every arm that is driven through the ``(query_xyz, features)`` interface.
QUERY_FORWARD_ARMS = (
    *TRANSOLVER_ARMS,
    *FNO_ARMS,
    *UNET_ARMS,
    *GNOT_ARMS,
    *P3D_ARMS,
    *MWT_ARMS,
    *UNO_ARMS,
    *CNO_ARMS,
    *GRAPHVIT_ARMS,
    *DILRESNET_ARMS,
    *GAT_ARMS,
    "dpot",
)


def features_of(
    sample: dict, device: torch.device, feature_dim: int = QUERY_FEATURE_DIM
) -> torch.Tensor:
    if int(feature_dim) == LEGACY_QUERY_FEATURE_DIM:
        features = torch.cat(
            (
                sample["previous_state"],
                sample["static_fx"][:, 3:4],
                sample["boundary_feat"][:, 5:6],
                sample["boundary_feat"][:, 2:5],
            ),
            dim=-1,
        )
    else:
        features = torch.cat(
            (
                sample["previous_state"],
                sample["static_fx"],
                sample["node_type"].unsqueeze(-1),
            ),
            dim=-1,
        )
    if features.shape[-1] != int(feature_dim):
        raise ValueError(
            f"feature_dim={feature_dim} but assembled {features.shape[-1]} channels"
        )
    return features.to(device)


_LATENT_GRID_CACHE: dict[tuple, torch.Tensor] = {}


def latent_grid_cached(xyz: torch.Tensor, resolution: int = 16) -> torch.Tensor:
    """latent_grid is rebuilt per sample today; the point set is shared."""
    key = (resolution, float(xyz.sum()), int(xyz.shape[0]))
    hit = _LATENT_GRID_CACHE.get(key)
    if hit is None:
        hit = latent_grid(xyz, resolution=resolution)
        _LATENT_GRID_CACHE[key] = hit
    return hit


def latent_grid(xyz: torch.Tensor, resolution: int = 16) -> torch.Tensor:
    low = xyz.amin(dim=0)
    high = xyz.amax(dim=0)
    axes = [torch.linspace(low[d], high[d], resolution, device=xyz.device) for d in range(3)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).unsqueeze(0)


def run_sample(
    model,
    name: str,
    sample: dict,
    device: torch.device,
    feature_dim: int = QUERY_FEATURE_DIM,
):
    xyz = sample["xyz"].to(device)
    features = features_of(sample, device, feature_dim)
    if name == "gino":
        prediction = model(
            input_geom=xyz.unsqueeze(0),
            latent_queries=latent_grid_cached(xyz),
            output_queries=xyz.unsqueeze(0),
            x=features.unsqueeze(0),
        )
        return prediction[0]
    if name == "gaot":
        from multibaseline.gaot3d_adapter import run_gaot_forward

        prediction = run_gaot_forward(
            model, pos=xyz, features=features, query_pos=xyz
        )
        return prediction
    if name == "abupt":
        n = xyz.shape[0]
        anchor = torch.arange(0, n, 32, device=xyz.device)
        mask_all = torch.ones(n, dtype=torch.bool, device=xyz.device)
        mask_all[anchor] = False
        query_idx = torch.nonzero(mask_all).squeeze(1)
        anchor_pos = xyz[anchor].unsqueeze(0)
        query_pos = xyz[query_idx].unsqueeze(0)
        condition = features[torch.cat((anchor, query_idx))].unsqueeze(0)
        geometry_pos = xyz[: min(1024, n)]
        super_idx = torch.arange(0, geometry_pos.shape[0], max(1, geometry_pos.shape[0] // 256),
                                 device=xyz.device)
        outputs = model(
            geometry_position=geometry_pos,
            geometry_supernode_idx=super_idx,
            surface_anchor_position=anchor_pos,
            volume_anchor_position=anchor_pos,
            surface_query_position=anchor_pos[:, :1],
            volume_query_position=query_pos,
            volume_condition=condition,
        )
        return outputs["volume"]
    if name in QUERY_FORWARD_ARMS:
        # Both consume the query-family feature vector and return the next
        # state; DPOT reshapes back to its 52x18x34 lattice internally.
        return model(query_xyz=xyz, features=features)
    if name in DEEPONET_OFFICIAL_ARMS:
        # the adapter slices to its own channel width internally (the state-only
        # ablation still needs the static block for its axis-order check)
        return model(query_xyz=xyz, features=features)
    raise ValueError(name)


def run_batch(
    model,
    name: str,
    samples: list[dict],
    device: torch.device,
    feature_dim: int = QUERY_FEATURE_DIM,
):
    """Batched forward where the vendor supports it.

    GINO's own docstring: batching is allowed when the geometry is shared across
    the batch - which is exactly our case (all frames of a robot use the same
    point set), so only ``x`` gets a batch dim.  Samples whose geometry differs
    fall back to per-sample forwards, keeping the result identical either way.
    """
    if name == "gaot":
        from multibaseline.gaot3d_adapter import run_gaot_forward_batched
        return run_gaot_forward_batched(
            model,
            pos_list=[s["xyz"].to(device) for s in samples],
            features_list=[features_of(s, device, feature_dim) for s in samples],
            query_list=[s["xyz"].to(device) for s in samples],
        )
    if name == "gino":
        xyz0 = samples[0]["xyz"]
        if all(torch.equal(s["xyz"], xyz0) for s in samples[1:]):
            x = torch.stack(
                [features_of(s, device, feature_dim) for s in samples]
            ).to(device)
            xyz = xyz0.to(device)
            return model(
                input_geom=xyz.unsqueeze(0),
                latent_queries=latent_grid_cached(xyz),
                output_queries=xyz.unsqueeze(0),
                x=x,
            )
    if name in QUERY_FORWARD_ARMS:
        xyz = torch.stack([s["xyz"] for s in samples]).to(device)
        x = torch.stack([features_of(s, device, feature_dim) for s in samples])
        return model(query_xyz=xyz, features=x)
    if name in DEEPONET_OFFICIAL_ARMS:
        xyz = torch.stack([s["xyz"] for s in samples]).to(device)
        x = torch.stack([features_of(s, device, feature_dim) for s in samples])
        return model(query_xyz=xyz, features=x)
    return torch.stack(
        [run_sample(model, name, s, device, feature_dim) for s in samples]
    )


def build_model(name: str, feature_dim: int = QUERY_FEATURE_DIM):
    """Build the official backbone with the query-family feature width."""
    if name == "gino":
        from multibaseline.official_backends import build_official_gino
        return build_official_gino(in_channels=int(feature_dim), out_channels=4)
    if name == "gaot":
        from multibaseline.gaot3d_adapter import build_robocfd_gaot3d
        return build_robocfd_gaot3d(
            input_channels=int(feature_dim),
            latent_tokens=(8, 8, 8),
            k_neighbors=16,
            radius=0.08,
        )
    if name == "abupt":
        from multibaseline.abupt_adapter import RoboCFDABUPT
        return RoboCFDABUPT(dim=192, state_channels=int(feature_dim))
    if name == "transolver":
        from multibaseline.transolver_adapter import build_official_transolver
        return build_official_transolver(fun_dim=int(feature_dim), out_dim=4)
    if name == "transolver_official_recipe":
        # Fairness control: the same official files, but the published recipe
        # (upstream exp_*.py defaults) instead of our larger configuration.
        # Everything else -- residual output, 16-channel input contract, batch
        # size, epochs, seed 17, full-test selection -- is identical.
        from multibaseline.transolver_adapter import build_official_transolver
        return build_official_transolver(
            fun_dim=int(feature_dim),
            out_dim=4,
            n_hidden=64,
            n_layers=3,
            n_heads=4,
            slice_num=32,
            mlp_ratio=1,
        )
    if name == "dpot":
        from multibaseline.dpot_adapter import build_robocfd_dpot
        return build_robocfd_dpot(in_channels=int(feature_dim), out_channels=4)
    if name == "fno":
        # Vendor neuraloperator FNO_Medium3d recipe, absolute output (faithful).
        from multibaseline.fno_adapter import build_official_fno_adapter
        return build_official_fno_adapter(input_channels=int(feature_dim))
    if name == "fno_res":
        # Ablation: same network, prediction expressed as prev + delta.
        from multibaseline.fno_adapter import build_official_fno_adapter
        return build_official_fno_adapter(
            input_channels=int(feature_dim), residual=True
        )
    if name == "unet":
        # Vendor RealPDEBench Unet3d, instantiated exactly as their loader does.
        from multibaseline.unet_adapter import build_official_unet_adapter
        return build_official_unet_adapter(input_channels=int(feature_dim))
    if name == "unet_res":
        # Ablation: same network, prediction expressed as prev + delta.
        from multibaseline.unet_adapter import build_official_unet_adapter
        return build_official_unet_adapter(
            input_channels=int(feature_dim), residual=True
        )
    if name == "gnot":
        # Vendor GNOT (multi-input variant), absolute next field.
        from multibaseline.gnot_adapter import build_official_gnot_adapter
        return build_official_gnot_adapter(feature_dim=int(feature_dim))
    if name == "gnot_res":
        # Ablation: same network, prediction expressed as prev + delta.
        from multibaseline.gnot_adapter import build_official_gnot_adapter
        return build_official_gnot_adapter(
            feature_dim=int(feature_dim), residual=True
        )
    if name == "p3d":
        # Vendor P3D backbone, single forward pass on the clean field.
        from multibaseline.p3d_adapter import build_official_p3d_adapter
        return build_official_p3d_adapter(input_channels=int(feature_dim))
    if name == "p3d_res":
        # Ablation: same network, prediction expressed as prev + delta.
        from multibaseline.p3d_adapter import build_official_p3d_adapter
        return build_official_p3d_adapter(
            input_channels=int(feature_dim), residual=True
        )
    if name == "mwt":
        # Vendor RealPDEBench multiwavelet transformer, absolute next field.
        from multibaseline.mwt_adapter import build_official_mwt_adapter
        return build_official_mwt_adapter(input_channels=int(feature_dim))
    if name == "uno":
        from multibaseline.uno_adapter import build_official_uno_adapter
        return build_official_uno_adapter(input_channels=int(feature_dim))
    if name == "cno":
        from multibaseline.cno_adapter import build_official_cno_adapter
        return build_official_cno_adapter(input_channels=int(feature_dim))
    if name == "graphvit":
        from multibaseline.graphvit_adapter import build_official_graphvit_adapter
        return build_official_graphvit_adapter(input_channels=int(feature_dim))
    if name in DILRESNET_ARMS:
        # DilResNet (dilated residual CNN, Stachenfeld et al. ICLR 2022):
        # full resolution everywhere, dilated convs for the receptive field,
        # absolute output, no lattice padding.
        from multibaseline.dilresnet_adapter import build_official_dilresnet_adapter
        return build_official_dilresnet_adapter(input_channels=int(feature_dim))
    if name in GAT_ARMS:
        # GAT (Velickovic et al. ICLR 2018) over the cached 6-NN lattice graph.
        from multibaseline.gat_adapter import build_official_gat_adapter
        return build_official_gat_adapter(input_channels=int(feature_dim))
    if name == "mwt_res":
        # Ablation: same network, prediction expressed as prev + delta.
        from multibaseline.mwt_adapter import build_official_mwt_adapter
        return build_official_mwt_adapter(
            input_channels=int(feature_dim), residual=True
        )
    if name == "deeponet":
        # Official RealPDEBench 3-D CNN DeepONet; branch sees the same 16
        # channels every other arm gets (state + static_fx + node_type).
        from multibaseline.deeponet_model import build_official_deeponet_adapter
        return build_official_deeponet_adapter(input_channels=int(feature_dim))
    if name == "deeponet_official_s4":
        # Ablation: branch sees only the 4 state channels (the most literal
        # reading of "the input function is the current state field").
        from multibaseline.deeponet_model import build_official_deeponet_adapter
        return build_official_deeponet_adapter(input_channels=4)
    if name == "deeponet_official_res":
        # Ablation: identical official architecture, residual output.  Kept
        # beside the absolute form so both numbers can be reported.
        from multibaseline.deeponet_model import build_official_deeponet_adapter
        return build_official_deeponet_adapter(
            input_channels=int(feature_dim), residual=True
        )
    raise ValueError(name)


def run_epoch(
    model,
    dataset: PersistentGraphDataset,
    indices: list[int],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    *,
    name: str,
    batch_size: int,
    max_samples: int | None = None,
    num_workers: int = 0,
    batch_forward: bool = True,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    eps_u: float = 1.0e-8,
    eps_p: float = 1.0e-8,
) -> dict[str, float]:
    training = optimizer is not None
    if mean is not None:
        mean = mean.to(device)
        std = std.to(device)
    model.train(training)
    if training:
        random.shuffle(indices)
    if max_samples is not None:
        indices = indices[:max_samples]
    total = 0.0
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        stream = sample_stream(dataset, indices, num_workers=num_workers)
        for samples in iter_batches(stream, batch_size):
            if training:
                optimizer.zero_grad(set_to_none=True)
            if batch_forward:
                prediction = run_batch(model, name, samples, device)
                volume_target = torch.stack([s["volume_target"] for s in samples]).to(device)
                volume_mask = torch.stack([s["volume_mask"] for s in samples]).to(device)
                surface_target = torch.stack([s["surface_target"] for s in samples]).to(device)
                surface_mask = torch.stack([s["surface_mask"] for s in samples]).to(device)
                weight = torch.stack([s["weight"] for s in samples]).to(device)
                pred_b = prediction.unsqueeze(0) if prediction.ndim == 2 else prediction
                if mean is not None and std is not None:
                    loss = balanced_relative_l2(
                        pred_b, volume_target, volume_mask, weight, mean, std, eps_u=eps_u, eps_p=eps_p
                    ).mean() + balanced_relative_l2(
                        pred_b, surface_target, surface_mask, weight, mean, std, eps_u=eps_u, eps_p=eps_p
                    ).mean()
                else:
                    loss = weighted_mse(pred_b, volume_target, volume_mask, weight)
                if training:
                    loss.backward()
                total += float(loss.detach()) * len(samples)
                count += len(samples)
            else:
                for sample in samples:
                    prediction = run_sample(model, name, sample, device)
                    volume_target = sample["volume_target"].to(device)
                    volume_mask = sample["volume_mask"].to(device)
                    surface_target = sample["surface_target"].to(device)
                    surface_mask = sample["surface_mask"].to(device)
                    weight = sample["weight"].to(device)
                    pred_b = prediction.unsqueeze(0) if prediction.ndim == 2 else prediction
                    if mean is not None and std is not None:
                        loss = balanced_relative_l2(
                            pred_b, volume_target.unsqueeze(0), volume_mask.unsqueeze(0),
                            weight.unsqueeze(0), mean, std, eps_u=eps_u, eps_p=eps_p,
                        ).mean() + balanced_relative_l2(
                            pred_b, surface_target.unsqueeze(0), surface_mask.unsqueeze(0),
                            weight.unsqueeze(0), mean, std, eps_u=eps_u, eps_p=eps_p,
                        ).mean()
                    else:
                        loss = weighted_mse(
                            pred_b, volume_target.unsqueeze(0), volume_mask.unsqueeze(0), weight.unsqueeze(0)
                        )
                    if training:
                        (loss / len(samples)).backward()
                    total += float(loss.detach())
                    count += 1
            if training:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
    return {"loss": total / max(count, 1), "samples": count}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=(
            "gino",
            "gaot",
            "abupt",
            *TRANSOLVER_ARMS,
            *FNO_ARMS,
            *UNET_ARMS,
            *GNOT_ARMS,
            *P3D_ARMS,
            *MWT_ARMS,
            *UNO_ARMS,
            *CNO_ARMS,
            *GRAPHVIT_ARMS,
            *DILRESNET_ARMS,
            *GAT_ARMS,
            "dpot",
            *DEEPONET_OFFICIAL_ARMS,
        ),
        required=True,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "robocfd4d_base.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from <output-dir>/checkpoint_last.pt (model + optimizer + epoch)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="also save checkpoints/epoch_XXX.pt every N epochs (0 = off)",
    )
    parser.add_argument(
        "--lr", type=float, default=1.0e-4, help="AdamW learning rate"
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--limit-volume-points", type=int)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="prefetch workers for per-sample preparation (0 = inline)")
    parser.add_argument("--validation-rollout-steps", type=int, default=49,
                        help="AR rollout validation: 0 = off, <0 = full trajectory, >0 = cap")
    parser.add_argument("--validation-rollout-max-trajs", type=int, default=0,
                        help="rollout trajectories (0 = all validation trajectories)")
    parser.add_argument("--validation-rollout-batch-size", type=int, default=0,
                        help="trajectories advanced together per forward (0 = 4)")
    parser.add_argument("--query-feature-dim", type=int, default=QUERY_FEATURE_DIM,
                        help=("node-feature width for the query family; "
                              f"{QUERY_FEATURE_DIM} = state+static_fx+node_type (current), "
                              f"{LEGACY_QUERY_FEATURE_DIM} = pre-2026-09-19 contract"))
    parser.add_argument("--batch-forward", action=argparse.BooleanOptionalAction, default=True,
                        help="batch samples that share geometry into one forward (default on)")
    parser.add_argument("--drop-boundary", action=argparse.BooleanOptionalAction, default=True,
                        help="zero boundary_feat (final baseline contract, default on)")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="TF32 matmuls on A100/A800 (default on)")
    parser.add_argument("--selection-samples", type=int, default=0,
                        help="per-epoch checkpoint selection uses this many validation samples (0 = all)")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    fast_math = enable_fast_math(bool(args.tf32))
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normalizer = StateNormalizer.from_json(args.normalizer)
    mean = torch.as_tensor(normalizer.mean, dtype=torch.float32)
    std = torch.as_tensor(normalizer.std, dtype=torch.float32)
    eps_u = float(getattr(normalizer, "eps_u", 1.0e-8))
    eps_p = float(getattr(normalizer, "eps_p", 1.0e-8))
    selection_split = resolve_selection_split(args.manifest)
    train_data = PersistentGraphDataset(
        args.manifest, "train", normalizer,
        volume_point_limit=args.limit_volume_points,
        include_surface=False,
        drop_boundary=args.drop_boundary,
    )
    val_data = PersistentGraphDataset(
        args.manifest, selection_split, normalizer,
        volume_point_limit=args.limit_volume_points,
        include_surface=False,
        drop_boundary=args.drop_boundary,
    )
    model = build_model(args.model, args.query_feature_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=1.0e-5
    )
    run_manifest = {
        "model": f"{args.model}_volumeonly_control",
        "config": str(args.config.resolve()),
        "data_manifest": str(args.manifest.resolve()),
        "normalizer": str(args.normalizer.resolve()),
        "query_feature_dim": int(args.query_feature_dim),
        # channel width the model itself consumes (differs for the DeepONet
        # state-only ablation) and its size, for the fairness table
        "input_channels": int(getattr(model, "input_channels", args.query_feature_dim)),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "query_feature_contract": (
            "previous_state(4)+static_fx(11)+node_type(1)"
            if int(args.query_feature_dim) != LEGACY_QUERY_FEATURE_DIM
            else "previous_state(4)+sdf(1)+fluid(t)(1)+wall(3) [legacy]"
        ),
        "batch_size": args.batch_size,
        "epoch_semantics": "one_full_pass_over_all_training_transitions",
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "loss_metric": "weighted_mse",
        "tf32": fast_math,
        "selection_samples": int(args.selection_samples),
        "selection_split": selection_split,
        "drop_boundary": bool(args.drop_boundary),
        "num_workers": int(args.num_workers),
        "surface_method": "grid_surface_and_volume",
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        sample = train_data[0]
        model.train()
        prediction = run_sample(model, args.model, sample, device)
        target = sample["target_state"].to(device)
        mask = sample["target_mask"].to(device)
        weight = sample["weight"].to(device)
        pred_b = prediction.unsqueeze(0) if prediction.ndim == 2 else prediction
        loss = weighted_mse(pred_b, target.unsqueeze(0), mask.unsqueeze(0), weight.unsqueeze(0))
        loss.backward()
        result = {
            "status": "passed",
            "model": args.model,
            "prediction_shape": list(prediction.shape),
            "active_nodes": int(mask.sum()),
            "loss": float(loss.detach().cpu()),
            "loss_finite": bool(torch.isfinite(loss)),
        }
        (args.output_dir / "preflight.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return
    history_path = args.output_dir / "epoch_history.csv"
    # ---- optional resume -------------------------------------------------
    # The box is shared and oversubscribed; a trainer can die at an epoch
    # boundary when the DataLoader cannot fork.  checkpoints already carry
    # model+optimizer+epoch, so continue instead of throwing away the run.
    start_epoch = 1
    best = float("inf")
    best_epoch = 0
    best_rollout = float("inf")
    best_rollout_epoch = 0
    best_rollout_overall = float("inf")
    resume_path = args.output_dir / "checkpoint_last.pt"
    if args.resume and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as exc:  # optimizer state is a nice-to-have
                print(f"[resume] optimizer state not restored: {exc}", flush=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if history_path.is_file():
            with history_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    try:
                        epoch_value = int(float(row["epoch"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    try:
                        value = float(row["validation_loss"])
                    except (KeyError, TypeError, ValueError):
                        value = float("nan")
                    if value == value and value < best:
                        best, best_epoch = value, epoch_value
                    try:
                        roll = float(
                            row.get(
                                "validation_rollout_balanced",
                                row.get("validation_rollout_relative_l2", "nan"),
                            )
                        )
                    except (TypeError, ValueError):
                        roll = float("nan")
                    if roll == roll and roll < best_rollout:
                        best_rollout, best_rollout_epoch = roll, epoch_value
        print(
            f"[resume] from {resume_path}: last epoch {start_epoch - 1}, "
            f"best_val={best:.4f}@{best_epoch}, best_roll={best_rollout:.4f}@{best_rollout_epoch}",
            flush=True,
        )
    if start_epoch > args.epochs:
        print(f"[resume] nothing to do: {start_epoch - 1} >= {args.epochs} epochs", flush=True)
        epoch = start_epoch - 1
    # A crashed writer can leave a zero-byte CSV (killed before the header was
    # flushed); appending to that would produce a headerless file, so rewrite the
    # header whenever the file is missing or empty.
    need_header = (not history_path.is_file()) or history_path.stat().st_size == 0
    if not need_header:
        with history_path.open(newline="", encoding="utf-8") as _reader:
            existing_header = next(csv.reader(_reader), None) or []
        if "validation_rollout_velocity" not in existing_header:
            # Old (pre-breakdown) curve: keep it beside the new one so the new
            # header with the split metrics can be written.
            history_path.replace(history_path.with_name("epoch_history.prev.csv"))
            need_header = True
    if start_epoch == 1 and history_path.is_file() and not need_header:
        # A fresh (non-resume) start must never destroy an existing curve: keep it
        # beside the new file instead of truncating it.
        history_path.replace(history_path.with_name("epoch_history.prev.csv"))
        need_header = True
    with history_path.open(
        "a" if (start_epoch > 1 and not need_header) else "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "epoch", "train_loss", "validation_loss",
                *ROLLOUT_CSV_FIELDS,
                "train_seconds", "val_seconds", "epoch_seconds",
                "gpu_peak_MiB", "gpu_reserved_MiB", "samples",
            ),
        )
        if start_epoch == 1 or need_header:
            writer.writeheader()
        train_indices = list(range(len(train_data)))
        # Per-epoch selection only needs enough test samples to rank epochs;
        # The final metrics use the full split.
        val_indices = selection_indices(
            val_data.samples, list(range(len(val_data))),
            int(args.selection_samples), seed=args.seed,
        )
        for epoch in range(start_epoch, args.epochs + 1):
            t_epoch = time.perf_counter()
            train_metrics = run_epoch(
                model, train_data, train_indices, device, optimizer,
                name=args.model, batch_size=args.batch_size, max_samples=args.max_samples,
                num_workers=args.num_workers, batch_forward=args.batch_forward,
                mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
            )
            t_train = time.perf_counter()
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model, val_data, val_indices, device, None,
                    name=args.model, batch_size=args.batch_size, max_samples=args.max_samples,
                    num_workers=args.num_workers, batch_forward=args.batch_forward,
                    mean=mean, std=std, eps_u=eps_u, eps_p=eps_p,
                )
            rollout_metrics = maybe_rollout_metrics(
                args, model, val_data, val_indices, device,
                lambda m, ss, d: run_batch(m, args.model, ss, d),
                num_workers=args.num_workers,
            )
            t_val = time.perf_counter()
            if device.type == "cuda":
                gpu_peak = torch.cuda.max_memory_allocated(device) / 2 ** 20
                gpu_reserved = torch.cuda.max_memory_reserved(device) / 2 ** 20
                torch.cuda.reset_peak_memory_stats(device)
            else:
                gpu_peak = gpu_reserved = 0.0
            writer.writerow({"epoch": epoch, "train_loss": train_metrics["loss"],
                             "validation_loss": validation_metrics["loss"],
                             **rollout_csv_row(rollout_metrics),
                             "train_seconds": round(t_train - t_epoch, 2),
                             "val_seconds": round(t_val - t_train, 2),
                             "epoch_seconds": round(t_val - t_epoch, 2),
                             "gpu_peak_MiB": round(gpu_peak, 1),
                             "gpu_reserved_MiB": round(gpu_reserved, 1),
                             "samples": train_metrics.get("samples", 0)})
            stream.flush()
            # NeuralOperator adds constructor kwargs (including Python callables)
            # under this key. The release reconstructs the model from its config.
            weights = model.state_dict()
            weights.pop("_metadata", None)
            torch.save({"epoch": epoch, "model": weights,
                        "optimizer": optimizer.state_dict(),
                        "validation_loss": validation_metrics["loss"]},
                       args.output_dir / "checkpoint_last.pt")
            checkpoint_every = int(getattr(args, "checkpoint_every", 0) or 0)
            if checkpoint_every > 0 and epoch % checkpoint_every == 0:
                ckpt_dir = args.output_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({"epoch": epoch, "model": weights,
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": validation_metrics["loss"]},
                           ckpt_dir / f"epoch_{epoch:03d}.pt")
            if validation_metrics["loss"] < best:
                best = validation_metrics["loss"]
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": weights,
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": best},
                           args.output_dir / "checkpoint_best.pt")
            rollout_score = rollout_metrics.get("balanced_mean")
            if rollout_score is None:
                rollout_score = rollout_metrics.get("relative_l2_mean")
            if rollout_score is not None and rollout_score < best_rollout:
                best_rollout = rollout_score
                best_rollout_epoch = epoch
                best_rollout_overall = rollout_metrics.get("relative_l2_mean", best_rollout_overall)
                torch.save({"epoch": epoch, "model": weights,
                            "optimizer": optimizer.state_dict(),
                            "validation_loss": validation_metrics["loss"],
                            "validation_rollout_balanced": best_rollout,
                            "validation_rollout_relative_l2": rollout_metrics.get("relative_l2_mean")},
                           args.output_dir / "checkpoint_best_rollout.pt")
            if epoch - best_epoch >= args.patience:
                break
        (args.output_dir / "summary.json").write_text(
            json.dumps({"model": run_manifest["model"], "epochs_completed": epoch,
                        "best_epoch": best_epoch, "best_validation_loss": best,
                        "best_rollout_epoch": best_rollout_epoch,
                        "best_validation_rollout_balanced": best_rollout,
                        "best_validation_rollout_relative_l2": best_rollout_overall,
                        "status": "completed"}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
