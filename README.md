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

Reported relative L2 errors (%) on **RoboCFD-4D Base**. Each rollout starts from the first frame and predicts the next 49 frames for each of 84 test trajectories. Mean L2 averages the velocity and pressure errors. Lower is better. **Bold** and <u>underline</u> mark the top two learned methods.

The original evaluators use different masks and point weights. Use `--protocol common` for a comparison with the same scoring rule across methods. See [evaluation protocols](baselines/README.md#evaluation-protocols).

<p align="center">
  <img src="assets/rollout_velocity_relL2.png" width="32%" alt="Velocity Rollout Relative L2">
  <img src="assets/rollout_pressure_relL2.png" width="32%" alt="Pressure Rollout Relative L2">
  <img src="assets/rollout_all_relL2.png" width="32%" alt="Overall Rollout Relative L2">
</p>

| Method | Avg. Vel L2 (%) ↓ | Avg. Pre L2 (%) ↓ | **Mean L2 (%) ↓** | Params | Checkpoint |
|--------|:-----------------:|:-----------------:|:-----------------:|:------:|------------|
| UNO | 55.86 | 188.72 | 122.29 | 3.01M | [`uno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/uno/checkpoint_best_rollout.pt)  |
| MWT | 50.08 | 65.19 | 57.64 | 5.49M | [`mwt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mwt/checkpoint_best_rollout.pt)  |
| GAT | 38.52 | 75.07 | 56.80 | 1.08M | [`gat`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gat/checkpoint_best_rollout.pt)  |
| GINO | 33.58 | 80.00 | 56.79 | 27.11M | [`gino`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gino/checkpoint_best_rollout.pt)  |
| DPOT | 35.79 | 74.29 | 55.04 | 3.88M | [`dpot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dpot/checkpoint_best_rollout.pt)  |
| CNO | 34.29 | 70.19 | 52.24 | 9.76M | [`cno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/cno/checkpoint_best_rollout.pt)  |
| GAOT | 32.50 | 69.30 | 50.90 | 11.25M | [`gaot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gaot/checkpoint_best_rollout.pt)  |
| Galerkin-Transformer | 25.68 | 72.36 | 49.02 | 0.32M | [`galerkin_transformer`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/galerkin_transformer/checkpoint_best_rollout.pt)  |
| GNOT | 34.40 | 63.02 | 48.71 | 0.55M | [`gnot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gnot/checkpoint_best_rollout.pt)  |
| PhysGTO | 23.57 | 64.40 | 43.98 | 2.41M | [`physgto`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/physgto/checkpoint_best_rollout.pt)  |
| FNO | 26.10 | 59.07 | 42.58 | 26.60M | [`fno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/fno/checkpoint_best_rollout.pt)  |
| Transolver | 23.28 | 61.79 | 42.53 | 1.51M | [`transolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/transolver/checkpoint_best_rollout.pt)  |
| BSMS | 24.17 | 57.35 | 40.76 | 0.58M | [`bsms`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/bsms/checkpoint_best_rollout.pt)  |
| GraphViT | 23.66 | 57.05 | 40.36 | 10.75M | [`graphvit`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/graphvit/checkpoint_best_rollout.pt)  |
| P3D | 26.41 | 53.27 | 39.84 | 11.24M | [`p3d`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/p3d/checkpoint_best_rollout.pt)  |
| DeepONet | 22.64 | 56.86 | 39.75 | 3.50M | [`deeponet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/deeponet/checkpoint_best_rollout.pt)  |
| MSPT | 23.14 | 56.34 | 39.74 | 4.76M | [`mspt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mspt/checkpoint_best_rollout.pt)  |
| GNS | 23.40 | 53.11 | 38.26 | 2.35M | [`gns`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gns/checkpoint_best_rollout.pt)  |
| AB-UPT | 23.00 | 53.44 | 38.22 | 8.79M | [`abupt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/abupt/checkpoint_best_rollout.pt)  |
| MGN | 22.22 | 53.83 | 38.02 | 2.33M | [`mgn`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mgn/checkpoint_best_rollout.pt)  |
| LinearNO | <u>20.81</u> | 55.16 | 37.99 | 3.33M | [`linearno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/linearno/checkpoint_best_rollout.pt)  |
| DilResNet | 22.57 | 49.52 | 36.05 | 2.33M | [`dilresnet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dilresnet/checkpoint_best_rollout.pt)  |
| U-Net | 21.33 | <u>48.12</u> | <u>34.73</u> | 3.60M | [`unet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/unet/checkpoint_best_rollout.pt)  |
| Persistence *(ref.)* | *23.09* | *59.09* | *41.09* | — | — |
| **DynaSolver (Ours)** | **18.20** | **43.33** | **30.76** | **8.62M** | [`dynasolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/dynasolver/checkpoint_best_rollout.pt)  |

---

## Installation

Use Python 3.10+ and PyTorch 2.2+. The examples were tested on Linux with Python 3.11 and PyTorch 2.5.1.

```bash
git clone https://github.com/Made-Gpt/DynaSolver.git
cd DynaSolver
conda create -n dynasolver python=3.11 -y && conda activate dynasolver
python -m pip install -r requirements.txt
```

---

## Quick Demo

Try one real Base test trajectory (`a1_u4_yaw_m20`) on CPU. The first run downloads and verifies about 165 MB of data and model files. No full dataset or baseline setup is needed.

```bash
python scripts/demo.py --device cpu
python scripts/demo.py --device cpu --offline --steps 49 --save-fields
```

The 49-step example gives about **26.81%** Mean L2 on this trajectory. See `runs/demo_a1/` for per-step metrics and the final predicted and reference fields in nondimensional units.

---

## Dataset & Checkpoints

### 1. Download RoboCFD-4D

Choose [RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D) Base for the results above or Mini for shorter training runs. Mini has no independent test split.

```bash
export DATA_DIR=./data

# RoboCFD-4D Base (48 GB, 216 train / 68 val / 84 test, 50 frames each)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/base/*" \
  --local_dir "${DATA_DIR}/RoboCFD-4D"

python scripts/verify_dataset.py --subset base

# RoboCFD-4D Mini (14.6 GB, 72 train / 40 val)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/mini/*" \
  --local_dir "${DATA_DIR}/RoboCFD-4D"

python scripts/verify_dataset.py --subset mini
```

Both manifests use paths relative to their own directory. The verification command checks both manifests, the training normalizer and every HDF5 file.

```text
${DATA_DIR}/
├── RoboCFD-4D/processed/52_18_34/
│   ├── base/  (datasets/<robot>/*.h5, manifest.json, temporal_manifest.json, normalizer_train216.json)
│   └── mini/  (datasets/<robot>/*.h5, manifest.json, temporal_manifest.json, normalizer_train72.json)
└── checkpoints/
    ├── dynasolver/       (checkpoint_best_rollout.pt, config.snapshot.yaml, normalizer.json, run_manifest.json)
    └── baselines/<name>/ (checkpoint_best_rollout.pt, normalizer.json, summary.json)
```

### 2. Download Pretrained Checkpoints

The downloader checks the weights and accompanying files from [Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines) automatically.

```bash
# List all available checkpoints
python scripts/download_checkpoints.py --list

# Download DynaSolver
python scripts/download_checkpoints.py --model dynasolver --out-dir "${DATA_DIR}/checkpoints"

# Verify a local download offline
python scripts/download_checkpoints.py --model dynasolver --verify-only

# Download specific baselines or all 24 checkpoints
python scripts/download_checkpoints.py --model unet dilresnet linearno mgn --out-dir "${DATA_DIR}/checkpoints"
python scripts/download_checkpoints.py --all --out-dir "${DATA_DIR}/checkpoints"
```

---

## Training & Evaluation

For a quick check, add `--max-test-trajs 1 --max-steps 4` to an evaluation command. Each run writes metrics to `rollout_vp.json` under its output directory.

### DynaSolver

Run these commands from the repository root. Training uses CUDA by default. Pass `--device cpu` for a CPU run.

```bash
# Evaluate the published Base checkpoint
bash scripts/dynasolver/eval_base.sh

# Train from scratch on one of the two splits
bash scripts/dynasolver/train_base.sh
bash scripts/dynasolver/train_mini.sh

# Evaluate your Mini model on its validation split
python -m dynasolver.eval --run-dir ./runs/dynasolver_mini --output-dir ./runs/eval_mini \
  --split validation --protocol selection \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/mini/temporal_manifest.json"
```

### Baselines

Persistence uses only the Base data. Each learned baseline has a launcher in `scripts/baselines/`. The [baseline guide](baselines/README.md) covers all 23 models and their dependencies.

```bash
# Persistence
bash scripts/baselines/persistence.sh

# U-Net
python -m pip install -r baselines/requirements-unet.txt
python baselines/scripts/fetch_vendors.py --only realpdebench
python scripts/download_checkpoints.py --model unet
bash scripts/baselines/unet.sh

# Train U-Net from scratch
MODE=train bash scripts/baselines/unet.sh
```

---

## Citation

The linked arXiv preprint is an earlier version. The results above refer to the RoboCFD-4D release in this repository.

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
