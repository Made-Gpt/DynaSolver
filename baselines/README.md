# RoboCFD-4D Multi-Baseline Suite

Unified training and autoregressive rollout evaluation harness for all **23 learned baselines** (plus `Persistence`) benchmarked against **DynaSolver** on **[RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)** (Table 2 of the paper, `52×18×34` grid, 50 frames, 31,824 points).

All pretrained baseline weights (~1.66 GB across 23 checkpoints) + the flagship DynaSolver checkpoint (33 MB) are hosted on ModelScope International at **[Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)** with exact SHA-256 digests in [`metadata/checkpoints.json`](metadata/checkpoints.json).

## Supported Baselines

| Family | Arms (`--arm`) | Trainer Script |
|--------|----------------|----------------|
| **Grid / Spectral / Conv** | `unet`, `dilresnet`, `fno`, `uno`, `cno`, `mwt`, `dpot`, `p3d` | `train_official_query_volumeonly.py` |
| **Transformer / Attention** | `transolver`, `gnot`, `gaot3d`, `abupt`, `gino`, `gk_transformer`, `linearno`, `mspt`, `physgto` | `train_official_query_volumeonly.py`, `train_official_lno_mspt_persistent.py`, `train_surface_point_persistent.py`, `train_official_physgto_persistent.py` |
| **Graph / Mesh** | `mgn_radius`, `gns_radius`, `bsms`, `graphvit`, `gat` | `train_dynamic_graph_persistent.py`, `train_surface_point_persistent.py`, `train_official_query_volumeonly.py` |
| **Operator (Branch-Trunk)** | `deeponet_official`, `deeponet` | `train_official_query_volumeonly.py`, `train_surface_point_persistent.py` |
| **Reference** | `persistence`, `zero` | `evaluate_persistence.py` |

---

## Quickstart

### 1. Fetch Pinned Upstream Backbones

Third-party baseline repositories are pinned in [`metadata/source_lock.json`](metadata/source_lock.json) rather than committed into git:

```bash
# List all pinned upstream repos (* = required for RoboCFD-4D)
python baselines/scripts/fetch_vendors.py --list

# Clone all RoboCFD-4D baseline backbones into baselines/vendor/
python baselines/scripts/fetch_vendors.py

# Or clone only specific backbones (e.g., U-Net / FNO / P3D / GNOT)
python baselines/scripts/fetch_vendors.py --only realpdebench neuraloperator p3d gnot
```

> **Note for GraphViT (`eagle_mesh_transformer`):** Ensure the 3D coordinate dimension fix described in `src/multibaseline/graphvit_waterlily.py` (`repeat(1, 1, 2)` → `mesh_pos.shape[-1]`) is applied for 3D RoboCFD-4D coordinates.

### 2. Download RoboCFD-4D & Pretrained Weights from ModelScope International

```bash
export DYNASOLVER_DATA=/path/to/your/data_root
pip install modelscope

# Dataset (Base split: 216 train / 68 val / 84 test)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/base/*" \
  --local_dir "$DYNASOLVER_DATA/RoboCFD-4D"

# Pretrained baseline weights (single arm, subset, or --all)
python scripts/download_checkpoints.py --model unet dilresnet fno --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"
```

### 3. Evaluate a Pretrained Baseline

`scripts/eval_waterlily20_baseline_rollout_vp.py` automatically uses this bundled `baselines/` directory:

```bash
source scripts/env.sh
python -u scripts/eval_waterlily20_baseline_rollout_vp.py \
  --arm unet \
  --run-dir "$DYNASOLVER_DATA/checkpoints/final_baselines/unet" \
  --manifest "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --normalizer "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --checkpoint checkpoint_best_rollout.pt \
  --split test \
  --metric-space nondim \
  --output-dir "$DYNASOLVER_DATA/runs/eval_baselines/unet"
```

### 4. Train a Baseline from Scratch

```bash
source scripts/env.sh
PYTHONPATH="$PWD/baselines/src:$PYTHONPATH" python -u baselines/scripts/train_official_query_volumeonly.py \
  --model unet_res \
  --manifest "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/manifest.json" \
  --normalizer "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --output-dir "$DYNASOLVER_DATA/runs/final_baselines/unet" \
  --epochs 200 --seed 17
```
