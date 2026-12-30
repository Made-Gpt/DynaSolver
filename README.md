<div align="center">

# DynaSolver: A Neural Operator for Autoregressive 4D Flow Prediction with Dynamic Boundaries

<p align="center">
  <a href="https://made-gpt.github.io/"><b>Rui Qian</b></a><sup>*1</sup> &nbsp;·&nbsp;
  <a href="https://daishibo.top/"><b>Shibo Dai</b></a><sup>*1</sup> &nbsp;·&nbsp;
  <a href="https://github.com/limy5"><b>Mengjun Lin</b></a><sup>*1</sup> &nbsp;·&nbsp;
  <a href="https://oscarhouhyk.github.io/Oscarhouhyk/"><b>Yuk-Kit Hou</b></a><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://sainingzhang.github.io/"><b>Saining Zhang</b></a><sup>‡3</sup> &nbsp;·&nbsp;
  <a href="https://libohan.pages.dev/"><b>Bohan Li</b></a><sup>4</sup> &nbsp;·&nbsp;
  <a href="https://yisuanwang.github.io/"><b>Junhao Chen</b></a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://sites.google.com/view/fromandto"><b>Hao Zhao</b></a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://licj15.github.io/"><b>Chaojian Li</b></a><sup>†5</sup>
</p>

<p align="center">
  <sup>1</sup>Tsinghua University &nbsp;·&nbsp;
  <sup>2</sup>Peking University &nbsp;·&nbsp;
  <sup>3</sup>Nanyang Technological University &nbsp;·&nbsp;
  <sup>4</sup>Shanghai Jiao Tong University &nbsp;·&nbsp;
  <sup>5</sup>HKUST
  <br>
  <sub><sup>*</sup>Equal contribution &nbsp;·&nbsp; <sup>‡</sup>Project leader &nbsp;·&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://made-gpt.github.io/DynaSolver-ProjectPage/"><img src="https://img.shields.io/badge/Project-Page-0A66C2?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.03595"><img src="https://img.shields.io/badge/arXiv-2611.03595-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D"><img src="https://img.shields.io/badge/Dataset-RoboCFD--4D-624AFF?style=for-the-badge" alt="RoboCFD-4D"></a>
  <a href="https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines"><img src="https://img.shields.io/badge/Checkpoints-Dynasolver__Baselines-00A67E?style=for-the-badge" alt="Dynasolver_Baselines"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/teaser.gif" width="90%" alt="DynaSolver Teaser">
</p>

</div>

**DynaSolver** is a neural operator for long-horizon autoregressive **4D (3D + time) CFD flow prediction** under continuously moving, articulated robot boundaries, evaluated on **[RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)** (23 articulated robots, 368 sequences, 18,400 time-resolved 3D CFD frames on a 52×18×34 grid with 31,824 points).

## Release Status

- [x] DynaSolver code & pretrained checkpoint
- [x] [RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D) dataset
- [x] 23-baseline code & pretrained checkpoints

## Repository Layout

```text
├── assets/         # README figures and rollout curves
├── configs/        # RoboCFD-4D Base and Mini configs
├── dynasolver/     # DynaSolver model, training, and evaluation
├── baselines/      # 23 baseline implementations and evaluation harness
└── scripts/        # Shell scripts for DynaSolver and each baseline
```

---

## Method Overview

### Dual-Stream Token-Space Operator

DynaSolver encodes spatial configurations, explicit boundary evolution, and causal flow history into compact surface and volume physical tokens via a single Fast Slice / Fast Deslice envelope around 8 dual-branch spatio-temporal blocks.

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="DynaSolver Architecture">
</p>

### Replay-Augmented Parallel Training (RAPT)

RAPT decouples autoregressive rollout generation from parallel block-causal supervision by mixing replay trajectories from the frozen previous-epoch checkpoint with ground-truth clips.

<p align="center">
  <img src="assets/training.png" width="90%" alt="Replay-Augmented Parallel Training">
</p>

---

## Main Results & Pretrained Model Zoo (RoboCFD-4D Base)

Full-rollout relative L2 errors (%) on **RoboCFD-4D Base** (84 test trajectories, 50 frames; lower is better; Mean L2 = (Avg. Vel + Avg. Pre) / 2). **Bold** denotes the best learned method and <u>underline</u> the second-best; *Persistence* is listed for reference. All pretrained checkpoints are available on [Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines).

<p align="center">
  <img src="assets/rollout_velocity_relL2.png" width="32%" alt="Velocity Rollout Relative L2">
  <img src="assets/rollout_pressure_relL2.png" width="32%" alt="Pressure Rollout Relative L2">
  <img src="assets/rollout_all_relL2.png" width="32%" alt="Overall Rollout Relative L2">
</p>

| Method | Avg. Vel L2 (%) ↓ | Avg. Pre L2 (%) ↓ | **Mean L2 (%) ↓** | Params | Checkpoint |
|--------|:-----------------:|:-----------------:|:-----------------:|:------:|------------|
| UNO | 55.86 | 188.72 | 122.29 | 3.01M | [`uno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/uno/checkpoint_best_rollout.pt) (11.5 MB) |
| MWT | 50.08 | 65.19 | 57.64 | 5.49M | [`mwt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mwt/checkpoint_best_rollout.pt) (21.0 MB) |
| GAT | 38.52 | 75.07 | 56.80 | 1.08M | [`gat`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gat/checkpoint_best_rollout.pt) (4.1 MB) |
| GINO | 33.58 | 80.00 | 56.79 | 27.11M | [`gino`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gino/checkpoint_best_rollout.pt) (103.4 MB) |
| DPOT | 35.79 | 74.29 | 55.04 | 3.88M | [`dpot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dpot/checkpoint_best_rollout.pt) (14.8 MB) |
| CNO | 34.29 | 70.19 | 52.24 | 9.76M | [`cno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/cno/checkpoint_best_rollout.pt) (37.3 MB) |
| GAOT | 32.50 | 69.30 | 50.90 | 11.25M | [`gaot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gaot/checkpoint_best_rollout.pt) (43.0 MB) |
| Galerkin-Transformer | 25.68 | 72.36 | 49.02 | 0.32M | [`galerkin_transformer`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/galerkin_transformer/checkpoint_best_rollout.pt) (1.2 MB) |
| GNOT | 34.40 | 63.02 | 48.71 | 0.55M | [`gnot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gnot/checkpoint_best_rollout.pt) (2.2 MB) |
| PhysGTO | 23.57 | 64.40 | 43.98 | 2.41M | [`physgto`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/physgto/checkpoint_best_rollout.pt) (9.2 MB) |
| FNO | 26.10 | 59.07 | 42.58 | 26.60M | [`fno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/fno/checkpoint_best_rollout.pt) (101.5 MB) |
| Transolver | 23.28 | 61.79 | 42.53 | 1.51M | [`transolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/transolver/checkpoint_best_rollout.pt) (5.8 MB) |
| BSMS | 24.17 | 57.35 | 40.76 | 0.58M | [`bsms`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/bsms/checkpoint_best_rollout.pt) (2.2 MB) |
| GraphViT | 23.66 | 57.05 | 40.36 | 10.75M | [`graphvit`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/graphvit/checkpoint_best_rollout.pt) (41.0 MB) |
| P3D | 26.41 | 53.27 | 39.84 | 11.24M | [`p3d`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/p3d/checkpoint_best_rollout.pt) (44.0 MB) |
| DeepONet | 22.64 | 56.86 | 39.75 | 3.50M | [`deeponet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/deeponet/checkpoint_best_rollout.pt) (13.4 MB) |
| MSPT | 23.14 | 56.34 | 39.74 | 4.76M | [`mspt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mspt/checkpoint_best_rollout.pt) (18.2 MB) |
| GNS | 23.40 | 53.11 | 38.26 | 2.35M | [`gns`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gns/checkpoint_best_rollout.pt) (9.1 MB) |
| AB-UPT | 23.00 | 53.44 | 38.22 | 8.79M | [`abupt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/abupt/checkpoint_best_rollout.pt) (33.6 MB) |
| MGN | 22.22 | 53.83 | 38.02 | 2.33M | [`mgn`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mgn/checkpoint_best_rollout.pt) (9.0 MB) |
| LinearNO | <u>20.81</u> | 55.16 | 37.99 | 3.33M | [`linearno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/linearno/checkpoint_best_rollout.pt) (12.8 MB) |
| DilResNet | 22.57 | 49.52 | 36.05 | 2.33M | [`dilresnet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dilresnet/checkpoint_best_rollout.pt) (8.9 MB) |
| U-Net | 21.33 | <u>48.12</u> | <u>34.73</u> | 3.60M | [`unet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/unet/checkpoint_best_rollout.pt) (13.8 MB) |
| Persistence *(ref.)* | *23.09* | *59.09* | *41.09* | — | — |
| **DynaSolver (Ours)** | **18.20** | **43.33** | **30.76** | **8.62M** | [`dynasolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/dynasolver/checkpoint_best_rollout.pt) (33.0 MB) |

---

## Installation

Requires Python >= 3.10 and PyTorch >= 2.2.

```bash
git clone https://github.com/Made-Gpt/DynaSolver.git
cd DynaSolver
conda create -n dynasolver python=3.10 -y && conda activate dynasolver
pip install -r requirements.txt
```

---

## Dataset & Checkpoints

### 1. Download RoboCFD-4D

Download the dataset from [RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D):

```bash
export DATA_DIR=./data

# RoboCFD-4D Base (368 trajectories: 216 train / 68 val / 84 test, 50 frames)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/base/*" \
  --local_dir "${DATA_DIR}/RoboCFD-4D"

# RoboCFD-4D Mini (112 trajectories: 72 train / 40 val)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/mini/*" \
  --local_dir "${DATA_DIR}/RoboCFD-4D"
```

Expected data layout:

```text
${DATA_DIR}/
├── RoboCFD-4D/processed/52_18_34/
│   ├── base/  (datasets/*.h5, manifest.json, temporal_manifest.json, normalizer_train216.json)
│   └── mini/  (datasets/*.h5, manifest.json, temporal_manifest.json, normalizer_train72.json)
└── checkpoints/
    ├── dynasolver/       (checkpoint_best_rollout.pt, config.snapshot.yaml, normalizer.json, run_manifest.json)
    └── baselines/<name>/ (checkpoint_best_rollout.pt, normalizer.json, summary.json)
```

### 2. Download Pretrained Checkpoints

Download checkpoints from [Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines):

```bash
# List all available checkpoints
python scripts/download_checkpoints.py --list

# Download DynaSolver (33.0 MB)
python scripts/download_checkpoints.py --model dynasolver --out-dir "${DATA_DIR}/checkpoints"

# Download specific baselines or all 24 checkpoints (594 MB total)
python scripts/download_checkpoints.py --model unet dilresnet linearno mgn --out-dir "${DATA_DIR}/checkpoints"
python scripts/download_checkpoints.py --all --out-dir "${DATA_DIR}/checkpoints"
```

---

## Training & Evaluation

### DynaSolver

```bash
# Evaluate pretrained DynaSolver on RoboCFD-4D Base
bash scripts/dynasolver/eval_base.sh

# Train DynaSolver on RoboCFD-4D Base
bash scripts/dynasolver/train_base.sh

# Train DynaSolver on RoboCFD-4D Mini
bash scripts/dynasolver/train_mini.sh
```

### 23 Baselines

Each baseline has its own self-contained shell script under `scripts/baselines/` (default `MODE=eval`; set `MODE=train` to train from scratch). See [`baselines/README.md`](baselines/README.md) for upstream backbone setup.

```bash
# Evaluate a pretrained baseline (e.g., U-Net, MGN, DeepONet, Galerkin-Transformer)
bash scripts/baselines/unet.sh
bash scripts/baselines/mgn.sh
bash scripts/baselines/deeponet.sh
bash scripts/baselines/galerkin_transformer.sh

# Train a baseline from scratch
MODE=train bash scripts/baselines/unet.sh
```

---

## Citation

```bibtex
@article{qian2026dynasolver,
  title         = {DynaSolver: A Neural Operator for Autoregressive 4D Flow Prediction with Dynamic Boundaries},
  author        = {Qian, Rui and Dai, Shibo and Lin, Mengjun and Hou, Yuk-Kit and Zhang, Saining and Li, Bohan and Chen, Junhao and Zhao, Hao and Li, Chaojian},
  journal       = {arXiv preprint arXiv:2611.03595},
  year          = {2026},
  eprint        = {2611.03595},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.03595}
}
```

## License

This project is released under the [MIT License](LICENSE).
