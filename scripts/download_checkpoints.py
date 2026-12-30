#!/usr/bin/env python3
"""Download and SHA-256 verify DynaSolver & 23-baseline weights from ModelScope.

All pretrained checkpoints for RoboCFD-4D Base (52x18x34, 50 frames) are hosted
on ModelScope (international endpoint) in a clean two-folder layout
(``dynasolver/`` and ``baselines/<arm>/``) at:
    https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines

Examples:
    # List available checkpoints, parameter counts, paper Mean L2, and sizes
    python scripts/download_checkpoints.py --list

    # Download only the flagship DynaSolver checkpoint (33.0 MB)
    python scripts/download_checkpoints.py --model dynasolver --verify --out-dir "$DYNASOLVER_DATA/checkpoints"

    # Download selected baselines
    python scripts/download_checkpoints.py --model unet dilresnet linearno fno --verify --out-dir "$DYNASOLVER_DATA/checkpoints"

    # Download everything (DynaSolver + all 23 baselines, ~594 MB) and verify SHA-256
    python scripts/download_checkpoints.py --all --verify --out-dir "$DYNASOLVER_DATA/checkpoints"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "baselines" / "metadata" / "checkpoints.json"
DEFAULT_ENDPOINT = "https://www.modelscope.ai"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def download_patterns(repo_id: str, patterns: list[str], out_dir: Path, endpoint: str) -> None:
    env = os.environ.copy()
    env["MODELSCOPE_ENDPOINT"] = endpoint
    env["MODELSCOPE_DOMAIN"] = endpoint.replace("https://", "").replace("http://", "")

    try:
        os.environ["MODELSCOPE_ENDPOINT"] = endpoint
        from modelscope.hub.snapshot_download import snapshot_download

        snapshot_download(
            model_id=repo_id,
            local_dir=str(out_dir),
            allow_patterns=patterns,
        )
        return
    except ImportError:
        pass

    cmd = ["modelscope", "download", "--model", repo_id, "--local_dir", str(out_dir)]
    for pat in patterns:
        cmd.extend(["--include", pat])
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def verify_files(catalog: dict, selected: list[str], out_dir: Path) -> int:
    failures = 0
    if "dynasolver" in selected:
        ds = catalog["dynasolver"]
        target = out_dir / ds["checkpoint_file"]
        if not target.is_file():
            print(f"[MISSING] dynasolver: {target}")
            failures += 1
        else:
            got = sha256_file(target)
            if got == ds["sha256"]:
                print(f"[OK]      dynasolver          ({ds['size_mb']:6.2f} MB) {got[:16]}...")
            else:
                print(f"[MISMATCH] dynasolver: expected {ds['sha256']}, got {got}")
                failures += 1

    by_arm = {c["arm"]: c for c in catalog["checkpoints"]}
    for name in selected:
        if name == "dynasolver":
            continue
        item = by_arm[name]
        target = out_dir / item["checkpoint_file"]
        if not target.is_file():
            print(f"[MISSING] {name}: {target}")
            failures += 1
        else:
            got = sha256_file(target)
            if got == item["sha256"]:
                print(f"[OK]      {name:18s}  ({item['size_mb']:6.2f} MB) {got[:16]}...")
            else:
                print(f"[MISMATCH] {name}: expected {item['sha256']}, got {got}")
                failures += 1
    return failures


def main() -> int:
    catalog = load_catalog()
    all_arms = [c["arm"] for c in catalog["checkpoints"]]
    valid_names = ["dynasolver"] + all_arms

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="List available checkpoints, metrics, and sizes.")
    parser.add_argument("--model", nargs="+", choices=valid_names, help="One or more model/arm names to download.")
    parser.add_argument("--all", action="store_true", help="Download DynaSolver flagship + all 23 baselines.")
    parser.add_argument("--verify", action="store_true", help="Verify SHA-256 checksums after download.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files without downloading.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("DYNASOLVER_DATA", "data")) / "checkpoints",
        help="Destination directory (default: $DYNASOLVER_DATA/checkpoints).",
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help=f"ModelScope endpoint (default: {DEFAULT_ENDPOINT}).")
    args = parser.parse_args()

    if args.list:
        ds = catalog["dynasolver"]
        print(f"ModelScope repo: {catalog['modelscope_url']}\n")
        print(f"  {'Model / Arm':18s}  {'Mean L2':>8s}  {'Params':>7s}  {'Size':>9s}  Path")
        print(f"  {'-'*18}  {'-'*8}  {'-'*7}  {'-'*9}  {'-'*42}")
        print(
            f"  {'dynasolver':18s}  {ds['summary']['test_mean_rel_l2_pct']:7.2f}%  "
            f"{ds['params']/1e6:6.2f}M  {ds['size_mb']:6.2f} MB  {ds['checkpoint_file']}"
        )
        for item in sorted(catalog["checkpoints"], key=lambda x: x["summary"]["test_mean_rel_l2_pct"]):
            print(
                f"  {item['arm']:18s}  {item['summary']['test_mean_rel_l2_pct']:7.2f}%  "
                f"{item['params']/1e6:6.2f}M  {item['size_mb']:6.2f} MB  {item['checkpoint_file']}"
            )
        total = ds["size_mb"] + catalog["total_baseline_size_mb"]
        print(f"\nTotal: 1 flagship + {len(all_arms)} baselines ({total:.2f} MB, weights-only plain PyTorch tensors)")
        return 0

    selected = valid_names if args.all else (args.model or [])
    if not selected:
        parser.error("Specify --list, --all, or --model <name ...>.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        patterns = ["checkpoints.json"]
        if "dynasolver" in selected:
            patterns.append("dynasolver/*")
        for name in selected:
            if name != "dynasolver":
                patterns.append(f"baselines/{name}/*")
        download_patterns(catalog["modelscope_repo"], patterns, args.out_dir, args.endpoint)

    if args.verify or args.verify_only:
        failures = verify_files(catalog, selected, args.out_dir)
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
