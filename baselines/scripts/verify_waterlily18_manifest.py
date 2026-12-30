#!/usr/bin/env python3
"""Sanity-check the packed 18x18x36 dataset before launching training.

Checks (all read-only):
  * manifest counts: trajectories per split, frames, transitions, points
  * per-file attrs: schema_id / grid / frame_preset / source_frame_ids
  * loss_weight distribution on a few sample frames (expect 0 / 1.0 / 1.5)
  * the two candidate loss masks, to quantify the audit item B1:
        main experiment : valid(t+1) & fluid(t+1)
        current baseline: valid(t+1) & (loss_weight > 0)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--files", type=int, default=6, help="how many H5 files to inspect")
    ap.add_argument("--frames-per-file", type=int, default=3)
    args = ap.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    trajs = payload["trajectories"]
    print(f"manifest: {args.manifest}")
    print(f"  schema_version={payload.get('schema_version')} "
          f"dataset_id={payload.get('dataset_metadata', {}).get('dataset_id')}")
    meta = payload.get("dataset_metadata", {})
    print(f"  grid={meta.get('grid')} subset_points={meta.get('subset_points')} "
          f"n_frames={meta.get('n_frames')} frame_preset={meta.get('frame_preset')}")
    print(f"  robots_train={len(meta.get('robots_train', []))} "
          f"robots_test={len(meta.get('robots_test', []))} split_id={meta.get('split_id')}")

    per_split = Counter(t["split"] for t in trajs)
    frames = sorted({int(t["frames"]) for t in trajs})
    points = sorted({int(t["points"]) for t in trajs})
    print(f"  trajectories: {dict(per_split)} total={len(trajs)}")
    print(f"  frames={frames} transitions={sorted({int(t['transitions']) for t in trajs})} "
          f"points={points}")

    per_robot = defaultdict(Counter)
    for t in trajs:
        per_robot[t["robot"]][t["split"]] += 1
    print(f"  robots: {len(per_robot)}")
    for robot in sorted(per_robot):
        c = per_robot[robot]
        print(f"    {robot:14s} train={c.get('train', 0):2d} test={c.get('test', 0):2d}")

    step = max(1, len(trajs) // max(args.files, 1))
    picked = trajs[::step][: args.files]
    print(f"\ninspecting {len(picked)} trajectories x {args.frames_per_file} frames")
    weight_hist: Counter = Counter()
    mask_only_weight = 0
    mask_valid_fluid = 0
    tot_cells = 0
    n_surface = 0
    n_nonfluid_surface = 0
    for rec in picked:
        with h5py.File(rec["hdf5_path"], "r") as handle:
            attrs = dict(handle.attrs)
            weight = np.asarray(handle["loss_weight"], dtype=np.float32)
            valid = np.asarray(handle["valid_mask"], dtype=bool)
            fluid = np.asarray(handle["fluid_mask"], dtype=bool)
            surf = np.asarray(handle["surface_mask"], dtype=bool)
            frames = int(handle["valid_mask"].shape[0])
            for frac in np.linspace(0.5, 0.9, args.frames_per_file):
                t1 = min(frames - 1, int(round(frac * (frames - 1))))
                m_weight = valid[t1] & (weight > 0)
                m_main = valid[t1] & fluid[t1]
                mask_only_weight += int(m_weight.sum())
                mask_valid_fluid += int(m_main.sum())
                tot_cells += int(weight.size)
                n_surface += int(surf[t1].sum())
                n_nonfluid_surface += int((surf[t1] & ~fluid[t1]).sum())
            for value, count in zip(*np.unique(weight, return_counts=True)):
                weight_hist[float(value)] += int(count)
        print(f"  {rec['trajectory_id']:28s} split={rec['split']:5s} "
              f"frames={frames} schema={attrs.get('schema_id')} "
              f"preset={attrs.get('frame_preset')} "
              f"src_frames=[{attrs.get('source_frame_ids', [None])[0]},"
              f"{attrs.get('source_frame_ids', [None, None])[-1]}]")

    print(f"\nloss_weight values (static, {tot_cells} cells): "
          f"{dict(sorted(weight_hist.items()))}")
    print(f"surface cells (mean/frame, sampled): {n_surface / max(len(picked) * args.frames_per_file, 1):.1f}")
    print(f"surface cells with fluid=0: {n_nonfluid_surface}")
    print("\nloss mask comparison over the sampled frames:")
    print(f"  main   valid & fluid        : {mask_valid_fluid} cells")
    print(f"  base   valid & (weight > 0) : {mask_only_weight} cells")
    delta = mask_only_weight - mask_valid_fluid
    print(f"  difference (baseline - main): {delta} cells "
          f"({100.0 * delta / max(mask_only_weight, 1):.3f}% of the baseline mask)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
