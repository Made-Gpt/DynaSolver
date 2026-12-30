#!/usr/bin/env python3
"""Clone pinned third-party baseline repositories listed in metadata/source_lock.json.

By default, clones only the repositories actively used by the RoboCFD-4D
23-baseline evaluation suite. Pass ``--all`` to clone every entry in the lock
file, or ``--only name1 name2`` to clone specific upstream repositories.

Example:
  python baselines/scripts/fetch_vendors.py
  python baselines/scripts/fetch_vendors.py --only neuraloperator p3d gnot
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASELINES_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = BASELINES_ROOT / "metadata" / "source_lock.json"

ROBOCFD4D_REQUIRED = frozenset(
    {
        "ab-upt",
        "bsms-gnn",
        "cno",
        "dpot",
        "eagle_mesh_transformer",
        "galerkin-transformer",
        "gaot-3d",
        "gnot",
        "linearno",
        "mspt",
        "neuraloperator",
        "p3d",
        "physgto",
        "realpdebench",
    }
)


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def fetch_repo(entry: dict, *, dry_run: bool = False) -> None:
    name = entry["name"]
    url = entry["url"]
    commit = entry["commit"]
    target = BASELINES_ROOT / entry["path"]
    if target.exists() and any(target.iterdir()):
        print(f"[skip] {name} already exists at {target}")
        return
    if dry_run:
        print(f"[dry-run] would clone {url} @ {commit} -> {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--no-checkout", url, str(target)])
    _run(["git", "checkout", commit], cwd=target)
    if entry.get("submodule_commit"):
        _run(["git", "submodule", "update", "--init", "--recursive"], cwd=target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Clone every repository in metadata/source_lock.json (including review-only repos).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Clone only the specified repository names.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available repository names and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be cloned without running git.",
    )
    args = parser.parse_args()

    payload = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    repos = payload["repositories"]
    if args.list:
        for r in repos:
            tag = "*" if r["name"] in ROBOCFD4D_REQUIRED else " "
            print(f" {tag} {r['name']:24s}  {r['commit'][:12]:12s}  {r['url']}")
        return 0

    if args.only:
        wanted = set(args.only)
        selected = [r for r in repos if r["name"] in wanted]
        unknown = wanted - {r["name"] for r in selected}
        if unknown:
            print(f"Unknown repository name(s): {sorted(unknown)}", file=sys.stderr)
            return 2
    elif args.all:
        selected = repos
    else:
        selected = [r for r in repos if r["name"] in ROBOCFD4D_REQUIRED]

    for entry in selected:
        fetch_repo(entry, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
