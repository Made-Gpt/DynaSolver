"""Validate baseline metadata catalog and upstream source lock."""

from __future__ import annotations

import json
from pathlib import Path

BASELINES_ROOT = Path(__file__).resolve().parents[1]


def test_checkpoints_catalog_schema() -> None:
    path = BASELINES_ROOT / "metadata" / "checkpoints.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 3
    assert data["modelscope_repo"] == "Made-QianRui/Dynasolver_Baselines"
    ds = data["dynasolver"]
    assert len(ds["sha256"]) == 64
    assert ds["checkpoint_file"] == "dynasolver/checkpoint_best_rollout.pt"
    assert ds["params"] == 8_620_380

    ckpts = data["checkpoints"]
    assert len(ckpts) == 23
    arms = set()
    for item in ckpts:
        arm = item["arm"]
        assert arm not in arms
        arms.add(arm)
        assert len(item["sha256"]) == 64
        assert item["size_mb"] > 0
        assert item["params"] > 0
        assert item["checkpoint_file"] == f"baselines/{arm}/checkpoint_best_rollout.pt"


def test_source_lock_schema() -> None:
    path = BASELINES_ROOT / "metadata" / "source_lock.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    repos = data["repositories"]
    assert len(repos) >= 15
    for r in repos:
        assert r["name"]
        assert r["url"].startswith("https://github.com/")
        assert r["commit"]
