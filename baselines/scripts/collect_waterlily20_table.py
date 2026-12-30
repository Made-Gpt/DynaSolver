#!/usr/bin/env python3
"""Collect per-arm eval_test.json files into one markdown comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("linearno", "mspt", "deeponet", "gk_transformer", "mgn_radius", "physgto")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows: list[dict] = []
    for arm in ARMS:
        path = args.runs_root / arm / "eval_test.json"
        if not path.is_file():
            rows.append({"arm": arm, "status": "missing"})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        row: dict = {
            "arm": arm,
            "status": "ok",
            "best_epoch": payload.get("checkpoint", {}).get("checkpoint_epoch"),
        }
        for scope in ("all", "volume", "surface"):
            for group in ("all", "wind_holdout", "cross_robot"):
                m = metrics.get(f"{scope}|{group}")
                if not m:
                    continue
                tag = f"{scope}_{group}"
                row[f"{tag}_mse"] = m["weighted_mse"]
                row[f"{tag}_relL2"] = m["relative_l2"]
                for c in ("u", "v", "w", "p"):
                    row[f"{tag}_{c}"] = m.get(f"rel_l2_{c}")
        rows.append(row)

    lines = [
        "# WaterLily 20-robot baselines — test split",
        "",
        "Selection: best checkpoint on **test** (no validation split exists); "
        "`boundary_feat` zeroed, node set = 24x24x48 grid, loss weight = `valid + 0.5*surface`.",
        "",
        "| arm | best epoch | test MSE (all) | relL2 (all) | volume MSE | volume relL2 | surface MSE | surface relL2 | cross-robot relL2 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['arm']} | — | (no eval yet) | | | | | | |")
            continue

        def fmt(key: str, nd: int = 4) -> str:
            v = r.get(key)
            return "—" if v is None else f"{v:.{nd}f}"

        lines.append(
            "| {arm} | {ep} | {a_mse} | {a_rel} | {v_mse} | {v_rel} | {s_mse} | {s_rel} | {x_rel} |".format(
                arm=r["arm"],
                ep=r.get("best_epoch"),
                a_mse=fmt("all_all_mse"),
                a_rel=fmt("all_all_relL2"),
                v_mse=fmt("volume_all_mse"),
                v_rel=fmt("volume_all_relL2"),
                s_mse=fmt("surface_all_mse"),
                s_rel=fmt("surface_all_relL2"),
                x_rel=fmt("all_cross_robot_relL2"),
            )
        )

    lines += [
        "",
        "Per-channel relative L2 (all mask):",
        "",
        "| arm | u | v | w | p |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] != "ok":
            continue
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                r["arm"],
                r.get("all_all_u") or float("nan"),
                r.get("all_all_v") or float("nan"),
                r.get("all_all_w") or float("nan"),
                r.get("all_all_p") or float("nan"),
            )
        )

    text = "\n".join(lines) + "\n"
    dest = args.out or (args.runs_root / "summary_table.md")
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"[table] wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
