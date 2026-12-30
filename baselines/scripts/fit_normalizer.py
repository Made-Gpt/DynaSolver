"""Fit the RoboCFD-4D state normalizer using only training frames."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dynasolver.data_provider.dynamic_cfd import (
    DynamicStateNormalizer,
    load_trajectory_manifest,
)

BASE = Path(os.environ.get("DATA_DIR", "data")) / "RoboCFD-4D/processed/52_18_34/base"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=BASE / "temporal_manifest.json"
    )
    parser.add_argument("--out", type=Path, default=Path("normalizer.json"))
    args = parser.parse_args()
    manifest = load_trajectory_manifest(args.manifest, require_all_splits=False)
    train = manifest.records_for_split("train", require_production_eligible=True)
    if not train:
        parser.error("No eligible training trajectories")
    # The fallback speed is used only when a trajectory has no speed of its own.
    speed = next(
        (row.speed_m_per_s for row in train if row.speed_m_per_s is not None), 1.0
    )
    meta = json.loads(args.manifest.read_text(encoding="utf-8")).get(
        "dataset_metadata", {}
    )
    normalizer = DynamicStateNormalizer.fit_from_manifest(
        manifest,
        u_ref_m_per_s=speed,
        l_ref_m=float(meta.get("l_ref_m", 1.0)),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(normalizer.to_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Fitted {len(train)} training trajectories and wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
