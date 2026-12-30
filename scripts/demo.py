#!/usr/bin/env python3
"""Run a single-trajectory DynaSolver rollout demo on a real RoboCFD-4D Base test case.

Downloads one test trajectory (a1_u4_yaw_m20) and the pretrained DynaSolver
checkpoint from ModelScope (reusing local cache on later runs), then runs 1-step
(default) or multi-step autoregressive rollout in nondimensional space.

Examples:
    python scripts/demo.py --device cpu
    python scripts/demo.py --device cuda --steps 49
"""

from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "dynasolver")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dynasolver.checkpoint import load_temporal_model, load_trajectory_arrays
from dynasolver.eval import rollout_vp
from dynasolver.metrics import resolve_scoring
from scripts.download_checkpoints import DEFAULT_ENDPOINT, load_catalog, sha256_file

DEFAULT_CASE_REL = "processed/52_18_34/base/datasets/a1/a1_u4_yaw_m20_g52x18x34.h5"
DEFAULT_SPEED = 4.0
# A test case from the Base release. Only these five files are needed.
CASE_DIGEST = "c7c24d8b517300499f45a50025040f83d6014f16963c86f5b965306367552fca"
DATA_REVISION = "df1132efb142d4bbf01aa82e2d0831cf03d2161c"
MODEL_REVISION = "97a3859519ed13d201d902af35e3ce15fbc065e5"


def _fetch(path: Path, url: str, digest: str, offline: bool) -> None:
    if path.is_file() and sha256_file(path) == digest:
        return
    if offline:
        raise RuntimeError(
            f"Missing or invalid cache entry: {path}. Retry without --offline."
        )
    import requests
    from tqdm import tqdm

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temp = None
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False
                ) as handle:
                    temp = Path(handle.name)
                    size = response.headers.get("Content-Length")
                    with tqdm(
                        total=int(size) if size and str(size).isdigit() else None,
                        desc=path.name,
                        unit="B",
                        unit_scale=True,
                        disable=not sys.stderr.isatty()
                        or path.suffix not in {".pt", ".h5"},
                    ) as progress:
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            handle.write(chunk)
                            progress.update(len(chunk))
            if sha256_file(temp) != digest:
                raise RuntimeError(f"Integrity check failed for {path.name}")
            temp.replace(path)
            return
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == 2:
                # HTTP exceptions can include a temporary signed redirect URL.
                reason = (
                    type(exc).__name__
                    if isinstance(exc, requests.RequestException)
                    else str(exc)
                )
                raise RuntimeError(
                    f"Could not download and verify {path.name}: {reason}"
                ) from None
            time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def _ensure_assets(
    cache_dir: Path, endpoint: str, offline: bool = False
) -> tuple[Path, Path]:
    catalog = load_catalog()
    model = catalog["dynasolver"]
    endpoint = endpoint.rstrip("/")
    model_url = (
        f"{endpoint}/models/{catalog['modelscope_repo']}/resolve/{MODEL_REVISION}"
    )
    data_url = f"{endpoint}/datasets/{catalog['dataset_repo']}/resolve/{DATA_REVISION}"
    ckpts = cache_dir / "checkpoints"
    case = cache_dir / "RoboCFD-4D" / DEFAULT_CASE_REL
    digests = {model["checkpoint_file"]: model["sha256"], **model["aux_sha256"]}
    entries = [(case, f"{data_url}/{DEFAULT_CASE_REL}", CASE_DIGEST)]
    entries.extend(
        (ckpts / key, f"{model_url}/{key}", val) for key, val in digests.items()
    )
    if not offline and not all(path.is_file() for path, _, _ in entries):
        print(
            "Preparing the pretrained model and one Base test trajectory (165 MB total)...",
            flush=True,
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(_fetch, *entry, offline) for entry in entries]
        for job in jobs:
            job.result()
    return ckpts / "dynasolver", case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="Rollout steps to predict (1..49, default: 1).",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data"))
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo_a1"))
    parser.add_argument(
        "--endpoint", default=os.environ.get("MODELSCOPE_ENDPOINT", DEFAULT_ENDPOINT)
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use verified local assets only."
    )
    parser.add_argument(
        "--save-fields",
        action="store_true",
        help="Save the last predicted field and reference as NPZ.",
    )
    args = parser.parse_args()

    if not 1 <= args.steps <= 49:
        parser.error("--steps must be between 1 and 49")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if device.type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        ckpt_dir, h5_path = _ensure_assets(args.cache_dir, args.endpoint, args.offline)
    except RuntimeError as exc:
        parser.error(str(exc))
    model, cfg, normalizer, manifest = load_temporal_model(
        ckpt_dir, device, checkpoint="checkpoint_best_rollout.pt"
    )
    n_points = int(manifest.get("points", 31824))
    traj = load_trajectory_arrays(
        h5_path,
        point_indices=np.arange(n_points, dtype=np.int64),
        normalizer=normalizer,
        speed=DEFAULT_SPEED,
    )
    tr_meta = manifest.get("training", {})
    history_frames = int(
        tr_meta.get("history_frames", cfg["model"].get("history_frames", 3))
    )
    parallel_causal_tf = bool(tr_meta.get("parallel_causal_tf", True))
    norm_mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
    norm_std = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)

    res = rollout_vp(
        model,
        traj,
        history_frames=history_frames,
        device=device,
        max_steps=int(args.steps),
        keyframe_timeline=None,
        parallel_causal_tf=parallel_causal_tf,
        metric_space="nondim",
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    if args.save_fields:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        t = res["steps"]
        mean = np.asarray(normalizer.mean, dtype=np.float32)
        std = np.asarray(normalizer.std, dtype=np.float32)
        np.savez_compressed(
            args.output_dir / f"fields_{t:02d}.npz",
            prediction=res["pred_state"][t] * std + mean,
            reference=res["gt_state"][t] * std + mean,
            points_world_m=traj["points"],
            valid=res["valid"][t],
            fluid=res["fluid"][t],
            weight=res["base_weight"],
        )
    vel_pct = res["relative_l2_velocity_mean"] * 100.0
    pre_pct = res["relative_l2_pressure_mean"] * 100.0
    mean_pct = 0.5 * (vel_pct + pre_pct)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "case": "a1_u4_yaw_m20",
        "steps": res["steps"],
        "metric_space": "nondim",
        **resolve_scoring("reported", baseline=False).metadata(),
        "avg_vel_rel_l2_pct": round(vel_pct, 2),
        "avg_pre_rel_l2_pct": round(pre_pct, 2),
        "mean_rel_l2_pct": round(mean_pct, 2),
        "per_step_vel_pct": [
            round(x * 100.0, 4) for x in res["per_step_relative_l2_velocity"]
        ],
        "per_step_pre_pct": [
            round(x * 100.0, 4) for x in res["per_step_relative_l2_pressure"]
        ],
    }
    out_json = args.output_dir / f"metrics_{res['steps']}steps.json"
    out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Case: a1_u4_yaw_m20 ({res['steps']} step(s), nondim)")
    print(f"  Velocity Rel-L2 : {vel_pct:.2f}%")
    print(f"  Pressure Rel-L2 : {pre_pct:.2f}%")
    print(f"  Mean L2         : {mean_pct:.2f}%")
    print(f"Saved metrics to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
