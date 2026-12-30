# RoboCFD-4D Baselines

Official implementations, training scripts, and rollout evaluation harness for all **23 learned baselines** (plus **Persistence**) benchmarked against **DynaSolver** on [RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D).

Pretrained weights for all 23 baselines are hosted on [Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines) under `baselines/<model>/`.

## Supported Models

| Family | Models (`scripts/baselines/<model>.sh`) |
|--------|-----------------------------------------|
| **Grid / Conv** | `unet`, `dilresnet`, `cno`, `p3d` |
| **Spectral / Operator** | `fno`, `uno`, `mwt`, `dpot`, `gino`, `deeponet` |
| **Transformer / Attention** | `linearno`, `abupt`, `mspt`, `transolver`, `physgto`, `gnot`, `galerkin_transformer`, `gaot` |
| **Graph / Mesh** | `mgn`, `gns`, `graphvit`, `bsms`, `gat` |
| **Reference** | `persistence` |

## Upstream Backbones

Third-party baseline backbones are pinned in [`metadata/source_lock.json`](metadata/source_lock.json) and fetched into `baselines/vendor/`:

```bash
python baselines/scripts/fetch_vendors.py --list
python baselines/scripts/fetch_vendors.py
```

Optional graph/operator dependencies (`torch-geometric`, `dgl`, `neuralop`) are only required when running the corresponding baseline families.

## Usage

Each model has a dedicated launch script under `scripts/baselines/<model>.sh`:

```bash
export DATA_DIR=./data

# Download weights
python scripts/download_checkpoints.py --model unet mgn deeponet --out-dir "${DATA_DIR}/checkpoints"

# Evaluate on RoboCFD-4D Base test split
bash scripts/baselines/unet.sh
bash scripts/baselines/mgn.sh
bash scripts/baselines/deeponet.sh

# Train from scratch (200 epochs, batch size 4, seed 17)
MODE=train bash scripts/baselines/unet.sh
```

See [`configs/robocfd4d_base.yaml`](configs/robocfd4d_base.yaml) for the complete baseline registry.
