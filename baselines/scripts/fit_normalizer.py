#!/usr/bin/env python3
"""Fit the final experiment's 4-channel state normalizer on the TRAIN split.

Mirrors qianrui's ``DynamicStateNormalizer.fit_from_manifest``:
  * per-trajectory speed-aware non-dimensionalisation
        u,v,w -> raw / speed        p -> (raw - 0) / speed**2
  * channel mean/std over every frame of every **train** trajectory, restricted
    to cells that are simultaneously ``valid_mask`` and ``fluid_mask``.

The fitted JSON is what every baseline trainer takes via ``--normalizer``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

MANIFEST = Path(
    os.path.expandvars(
        "${DYNASOLVER_DATA}/manifests/"
        "waterlily20_grid18x18x36_n11664_f30_kinematic_temporal_manifest.json"
    )
)
OUT = MANIFEST.parent / "normalizer.json"
MIN_STD = 1e-8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train = [t for t in manifest["trajectories"] if t["split"] == "train"]
    if not train:
        raise SystemExit("manifest has no train trajectories")

    total = 0
    channel_sum = np.zeros(4, dtype=np.float64)
    channel_sq = np.zeros(4, dtype=np.float64)
    l_refs: list[float] = []

    for rec in train:
        speed = float(rec.get("speed_m_per_s") or 8.0)
        l_refs.append(float(rec.get("l_ref_m", 1.0)))
        with h5py.File(rec["hdf5_path"], "r") as h:
            state = h["state_raw"]
            valid = h["valid_mask"]
            fluid = h["fluid_mask"]
            frames = int(h.attrs["frames"])
            for t in range(frames):
                active = np.asarray(valid[t], dtype=bool) & np.asarray(fluid[t], dtype=bool)
                if not np.any(active):
                    continue
                raw = np.asarray(state[t], dtype=np.float64)[active]
                nd = raw.copy()
                nd[:, :3] /= speed
                nd[:, 3] = nd[:, 3] / (speed**2)
                if not np.isfinite(nd).all():
                    raise ValueError(f"non-finite non-dimensional state in {rec['trajectory_id']} frame {t}")
                channel_sum += nd.sum(axis=0)
                channel_sq += np.square(nd).sum(axis=0)
                total += int(nd.shape[0])

    mean = channel_sum / total
    var = np.maximum(channel_sq / total - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(var), MIN_STD)

    payload = {
        "state_dim": 4,
        "u_ref_m_per_s": float(np.mean([r.get("speed_m_per_s") or 8.0 for r in train])),
        "l_ref_m": float(np.mean(l_refs)) if l_refs else 1.0,
        "p_farfield_kinematic": 0.0,
        "positive_floor": 1e-12,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "provenance": {
            "fitted_on": str(args.manifest),
            "split": "train",
            "trajectories": len(train),
            "cells": total,
            "nondim": "u,v,w/speed ; p/speed^2",
            "l_ref_per_robot_mean": float(np.mean(l_refs)) if l_refs else 1.0,
            "l_ref_per_robot_min": float(np.min(l_refs)) if l_refs else 1.0,
            "l_ref_per_robot_max": float(np.max(l_refs)) if l_refs else 1.0,
        },
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "normalizer_fit", "out": str(args.out),
                      "trajectories": len(train), "cells": total,
                      "mean": payload["mean"], "std": payload["std"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
