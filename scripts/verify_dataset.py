#!/usr/bin/env python3
"""Verify a local RoboCFD-4D Base or Mini release without network access."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_checkpoints import sha256_file


def verify_subset(directory: Path, checksums: dict[str, str]) -> int:
    """Check the two manifests and normalizer before trusting any paths."""
    for filename, expected in checksums.items():
        path = directory / filename
        if sha256_file(path) != expected:
            raise ValueError(
                f"Release metadata differs from the expected version: {path}"
            )
    manifest = json.loads(
        (directory / "temporal_manifest.json").read_text(encoding="utf-8")
    )
    entries = manifest["trajectories"]
    for i, row in enumerate(entries, 1):
        path = directory / row["hdf5_path"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Integrity check failed for {path}")
        if i % 50 == 0:
            print(f"Checked {i}/{len(entries)} trajectories", flush=True)
    return len(entries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=("base", "mini"), required=True)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data"))
    )
    args = parser.parse_args()
    checksums = json.loads(
        (ROOT / "configs/dataset_checksums.json").read_text(encoding="utf-8")
    )
    directory = args.data_dir / "RoboCFD-4D/processed/52_18_34" / args.subset
    try:
        count = verify_subset(directory, checksums[args.subset])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"[OK] {args.subset}: both manifests, normalizer and {count} trajectories")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
