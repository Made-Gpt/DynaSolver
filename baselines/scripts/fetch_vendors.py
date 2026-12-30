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
import tempfile
from pathlib import Path

BASELINES_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = BASELINES_ROOT / "metadata" / "source_lock.json"

ROBOCFD4D_REQUIRED = frozenset(
    {
        "ab-upt",
        "dpot",
        "eagle_mesh_transformer",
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


def _verify_checkout(target: Path, entry: dict) -> None:
    if not (target / ".git").exists():
        raise RuntimeError(
            f"{target} is not a Git checkout. Move it aside before fetching."
        )
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=target, text=True
    ).strip()
    if head != entry["commit"]:
        raise RuntimeError(
            f"{target} is at {head}, expected {entry['commit']}. Move it aside before fetching."
        )
    if entry.get("submodule_commit"):
        status = subprocess.check_output(
            ["git", "submodule", "status"], cwd=target, text=True
        )
        if not status.startswith(" " + entry["submodule_commit"] + " "):
            raise RuntimeError(f"Missing or unexpected submodule revision in {target}")
    if entry.get("patch"):
        patch = BASELINES_ROOT / entry["patch"]
        check = subprocess.run(
            ["git", "apply", "--reverse", "--check", str(patch)], cwd=target
        )
        if check.returncode:
            raise RuntimeError(
                f"{target} needs {patch.name}. Move it aside and run the fetcher again."
            )


def fetch_repo(entry: dict, *, dry_run: bool = False) -> None:
    name, url, commit = entry["name"], entry["url"], entry["commit"]
    target = BASELINES_ROOT / entry["path"]
    if dry_run:
        print(f"[dry-run] {url} @ {commit} -> {target}")
        return
    if target.exists() and any(target.iterdir()):
        _verify_checkout(target, entry)
        print(f"[ok] {name} @ {commit[:12]}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # Only expose a vendor directory after checkout, submodules and patches succeed.
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=target.parent) as work:
        checkout = Path(work) / "repo"
        _run(["git", "init", "--quiet", str(checkout)])
        _run(["git", "remote", "add", "origin", url], cwd=checkout)
        _run(["git", "fetch", "--depth=1", "origin", commit], cwd=checkout)
        _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=checkout)
        if entry.get("submodule_commit"):
            _run(["git", "submodule", "update", "--init", "--recursive"], cwd=checkout)
        if entry.get("patch"):
            _run(["git", "apply", str(BASELINES_ROOT / entry["patch"])], cwd=checkout)
        _verify_checkout(checkout, entry)
        checkout.rename(target)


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
        try:
            fetch_repo(entry, dry_run=args.dry_run)
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            print(f"Could not prepare {entry['name']}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
