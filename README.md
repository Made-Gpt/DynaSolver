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
  <a href="https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D"><img src="https://img.shields.io/badge/Dataset-RoboCFD--4D-624AFF?style=for-the-badge" alt="RoboCFD-4D Dataset"></a>
  <a href="https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines"><img src="https://img.shields.io/badge/Model_Zoo-ModelScope-00A67E?style=for-the-badge" alt="Pretrained Model Zoo"></a>
  <a href="https://github.com/Made-Gpt/DynaSolver/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Made-Gpt/DynaSolver/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://made-gpt.github.io/DynaSolver-ProjectPage/"><b>🌐 Project Page</b></a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.03595"><b>📄 Paper (PDF)</b></a>
  &nbsp;·&nbsp;
  <a href="https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D"><b>📦 RoboCFD-4D Dataset</b></a>
  &nbsp;·&nbsp;
  <a href="https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines"><b>🧠 Pretrained Weights</b></a>
  &nbsp;·&nbsp;
  <a href="baselines/README.md"><b>🧪 23-Baseline Suite</b></a>
</p>

<p align="center">
  <img src="assets/teaser.gif" width="90%" alt="DynaSolver 4D Flow Prediction Teaser">
</p>

</div>

**DynaSolver** is a neural operator for long-horizon autoregressive **4D (3D + time) CFD flow prediction** under continuously moving, articulated robot boundaries, benchmarked on **[RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)** (**23 articulated robots**, **368 sequences**, **18,400 time-resolved 3D CFD frames** on a $52 \times 18 \times 34$ grid with $31{,}824$ Eulerian query points).

> **Architecture naming:** In YAML configs and checkpoints, DynaSolver is registered as `TemporalTransolver`; `DynaSolver` is an equivalent alias in `dynasolver.models.model_factory`.

---

## Highlights

- **Single-Pass Dual-Stream Token Operator:** Replaces per-layer point–token slicing with a single **Fast Slice / Fast Deslice** envelope around $L=8$ dual-branch (**Surface & Volume**) spatio-temporal blocks (intra-domain self-attention + asymmetric surface–volume cross-attention + block-causal temporal attention with RoPE).
- **Replay-Augmented Parallel Training (RAPT):** Decouples autoregressive rollout generation from parallel block-causal dense supervision, delivering **~4.7× faster training** than sequential unrolling while suppressing long-horizon exposure bias.
- **Strong Long-Horizon Accuracy:** Achieves **30.76% Mean Rel-$L_2$** on RoboCFD-4D Base — a **−11.4%** relative error reduction over the strongest learned baseline (`U-Net`, 34.73%) and **−25.1%** over `Persistence` (41.09%).
- **Turnkey Open-Source Ecosystem:** Full DynaSolver code, unified **23-baseline suite** ([`baselines/`](baselines/README.md)), **RoboCFD-4D** dataset ([ModelScope](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)), **pretrained Model Zoo** ([`Made-QianRui/Dynasolver_Baselines`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)) with SHA-256 verification, and a 30-second zero-download CPU smoke demo.

## Release Status

- [x] Core DynaSolver architecture (`surface_volume_latent` & `unified_latent`), RAPT training, balanced nondim Rel-$L_2$ loss, and unit test suite
- [x] **[RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)** dataset on ModelScope (`processed/52_18_34/base`, `mini`, and `raw` 23 articulated robot descriptions)
- [x] Unified **23-baseline** training & rollout evaluation suite ([`baselines/`](baselines/README.md)) + pinned upstream vendor lock
- [x] **Pretrained Model Zoo** at **[Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)** (flagship DynaSolver + all 23 RoboCFD-4D Base baselines) with automated downloader (`scripts/download_checkpoints.py`) and SHA-256 catalog
- [x] Zero-download end-to-end synthetic dataset smoke demo (`scripts/make_toy_dataset.py`)

---

## Method Overview

### 1. Efficient Token-Space Temporal Operator

DynaSolver conditions on spatial configuration $c_t \in \mathbb{R}^{N\times 11}$, explicit boundary evolution $b_{t-1\to t} \in \mathbb{R}^{N\times 8}$, and causal flow history $\mathcal{Q}_t$ over a window of $W$ transitions. A single **Fast Slice / Fast Deslice** pair encloses $L=8$ dual-branch (**Surface & Volume**) spatio-temporal blocks followed by a lightweight 2-layer pointwise MLP residual decoder.

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="DynaSolver Architecture Overview">
</p>

### 2. Replay-Augmented Parallel Training (RAPT)

To bridge train–inference exposure bias without the sequential cost of dense backpropagation through time, **RAPT** generates rollout trajectories using the frozen previous-epoch checkpoint and mixes replay clips with clean ground-truth clips under parallel block-causal supervision.

<p align="center">
  <img src="assets/training.png" width="90%" alt="Replay-Augmented Parallel Training (RAPT)">
</p>

---

## Main Results on RoboCFD-4D Base

Full-rollout relative $L_2$ error (%) in nondimensional space across selected autoregressive steps and full-trajectory averages (Table 2 of the paper; 50 frames, $31{,}824$ points; lower is better):

| Method | Vel $L_2$ (t=1) ↓ | Vel $L_2$ (t=18) ↓ | Vel $L_2$ (t=48) ↓ | Pre $L_2$ (t=18) ↓ | Pre $L_2$ (t=48) ↓ | Avg. Vel $L_2$ ↓ | Avg. Pre $L_2$ ↓ | **Mean $L_2$ ↓** |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Persistence *(ref.)* | 11.90 | 23.49 | 24.61 | 56.58 | 66.16 | 23.09 | 59.09 | 41.09 |
| FNO | 9.59 | 25.22 | 33.30 | 59.23 | 68.73 | 26.10 | 59.07 | 42.58 |
| Transolver | 10.51 | 22.81 | 27.35 | 62.06 | 71.64 | 23.28 | 61.79 | 42.53 |
| GraphViT | 5.80 | 23.89 | 27.75 | 56.20 | 65.97 | 23.66 | 57.05 | 40.36 |
| P3D | 7.99 | 25.94 | 32.09 | 54.05 | 57.50 | 26.41 | 53.27 | 39.84 |
| MSPT | 7.28 | 23.30 | 27.27 | 55.80 | 66.76 | 23.14 | 56.34 | 39.74 |
| GNS | 5.43 | 24.07 | 27.89 | 53.88 | 62.89 | 23.40 | 53.11 | 38.26 |
| AB-UPT | 17.67 | 23.20 | 24.03 | 55.15 | 54.28 | 23.00 | 53.44 | 38.22 |
| MGN | **4.90** | 22.24 | 27.31 | 53.76 | 67.52 | 22.22 | 53.83 | 38.02 |
| LinearNO | 10.37 | 21.15 | 22.51 | 56.45 | 59.55 | 20.81 | 55.16 | 37.99 |
| DilResNet | 7.16 | 23.55 | 24.98 | 51.94 | 51.90 | 22.57 | 49.52 | 36.05 |
| U-Net | 5.58 | 22.60 | 23.94 | 49.83 | 53.39 | 21.33 | 48.12 | 34.73 |
| **DynaSolver (Ours)** | 9.96 | **18.45** | **19.24** | **43.41** | **45.50** | **18.20** | **43.33** | **30.76** |

> For full 23-baseline code, training/evaluation scripts, pinned upstream commits, and checkpoint SHA-256 hashes, see [`baselines/README.md`](baselines/README.md).

---

## Pretrained Model Zoo (ModelScope)

All RoboCFD-4D Base (`52×18×34`, 50 frames) pretrained checkpoints — **flagship DynaSolver (`S=32, W=4`)** and **all 23 baselines** — are hosted on ModelScope International at **[Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)** (with exact SHA-256 digests in [`baselines/metadata/checkpoints.json`](baselines/metadata/checkpoints.json)):

| Pack | Path in ModelScope Repo | Size | Config |
|------|-------------------------|:----:|--------|
| **DynaSolver Flagship (`S=32, W=4`)** | `dynasolver/ours_s32/checkpoint_best_rollout.pt` | 33.0 MB | [`configs/dynasolver_s32_robocfd4d_base.yaml`](configs/dynasolver_s32_robocfd4d_base.yaml) |
| **23 RoboCFD-4D Baselines** | `final_baselines/<arm>/checkpoint_best_rollout.pt` | 1.66 GB | [`baselines/README.md`](baselines/README.md) |

### Download & Verify Checkpoints

```bash
export DYNASOLVER_DATA=/path/to/your/data_root
pip install modelscope

# List all 24 checkpoints and sizes
python scripts/download_checkpoints.py --list

# Download & SHA-256 verify flagship DynaSolver (33 MB)
python scripts/download_checkpoints.py --model dynasolver --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"

# Download specific baselines (or pass --all for all 24 checkpoints)
python scripts/download_checkpoints.py --model unet dilresnet linearno fno --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"
```

<details>
<summary>Alternative: Direct <code>modelscope download</code> CLI (note international endpoint)</summary>

> **Important:** Both `RoboCFD-4D` and `Dynasolver_Baselines` are hosted on **ModelScope International (`www.modelscope.ai`)**. Set `MODELSCOPE_ENDPOINT=https://www.modelscope.ai` when using the `modelscope` CLI or SDK.

```bash
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --model Made-QianRui/Dynasolver_Baselines \
  --include "dynasolver/ours_s32/*" \
  --local_dir "$DYNASOLVER_DATA/checkpoints"
```

</details>

---

## Installation

Requires **Python ≥ 3.10** and **PyTorch ≥ 2.2** (CUDA recommended for RoboCFD-4D training; CPU suffices for unit tests and the synthetic demo).

```bash
git clone https://github.com/Made-Gpt/DynaSolver.git
cd DynaSolver

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Register repo root and dynasolver/ on PYTHONPATH
source scripts/env.sh
```

| Environment Variable / Extra | Purpose |
|------------------------------|---------|
| `DYNASOLVER_DATA` | Root directory for downloaded RoboCFD-4D data, runs, and checkpoints |
| `MODELSCOPE_ENDPOINT` | Set to `https://www.modelscope.ai` when downloading RoboCFD-4D or pretrained weights |
| `GEOPT_CHECKPOINT` | Optional GeoPT spatial backbone weights (`--initialization geopt_pretrained`) |
| `flash-attn`, `torch-geometric`, `dgl` | Optional flash-attention speedup or graph/MSPT/GNOT baseline paths |

---

## Quickstart (No Download Required)

### 1. Run the unit test suite

```bash
source scripts/env.sh
pytest -q
```

### 2. Run a 30-second end-to-end synthetic `train → rollout eval` demo (CPU)

```bash
source scripts/env.sh
python scripts/make_toy_dataset.py --out-dir /tmp/dynasolver_toy

python -u scripts/train_temporal_cfd.py \
  --config /tmp/dynasolver_toy/toy_config.yaml \
  --manifest /tmp/dynasolver_toy/manifest.json \
  --normalizer-path /tmp/dynasolver_toy/normalizer.json \
  --output-dir /tmp/dynasolver_toy/run \
  --device cpu

python -u scripts/eval_waterlily20_rollout_vp.py \
  --run-dir /tmp/dynasolver_toy/run \
  --checkpoint checkpoint_best.pt \
  --manifest /tmp/dynasolver_toy/manifest.json \
  --output-dir /tmp/dynasolver_toy/eval \
  --device cpu
```

---

## Dataset, Training & Evaluation on RoboCFD-4D

### 1. Download RoboCFD-4D from ModelScope

The complete **RoboCFD-4D** benchmark (`processed/52_18_34/base`, `processed/52_18_34/mini`, and `raw` 23 articulated robot descriptions) is hosted at **[Made-QianRui/RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)**:

```bash
export DYNASOLVER_DATA=/path/to/your/data_root
pip install modelscope

# Base split: 368 trajectories (216 train / 68 val / 84 test), 50 frames, 31,824 points
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/base/*" \
  --local_dir "$DYNASOLVER_DATA/RoboCFD-4D"

# Optional Mini split for fast ablations: 112 trajectories (72 train / 40 val)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/mini/*" \
  --local_dir "$DYNASOLVER_DATA/RoboCFD-4D"
```

See [`docs/DATA.md`](docs/DATA.md) for the complete HDF5/Manifest/Normalizer schema and [`docs/kinematic_claim_dataset.md`](docs/kinematic_claim_dataset.md) for legacy WaterLily20 (`18×18×36`) split details.

### 2. Evaluate Pretrained DynaSolver Flagship (`S=32, W=4`)

```bash
source scripts/env.sh

python -u scripts/eval_waterlily20_rollout_vp.py \
  --run-dir "$DYNASOLVER_DATA/checkpoints/dynasolver/ours_s32" \
  --checkpoint checkpoint_best_rollout.pt \
  --manifest "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --split test \
  --metric-space nondim \
  --output-dir "$DYNASOLVER_DATA/runs/eval_dynasolver_s32" \
  --label dynasolver_s32
```

### 3. Train DynaSolver from Scratch on RoboCFD-4D Base

```bash
source scripts/env.sh

python -u scripts/train_temporal_cfd.py \
  --config configs/dynasolver_s32_robocfd4d_base.yaml \
  --manifest "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --normalizer-path "$DYNASOLVER_DATA/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --output-dir "$DYNASOLVER_DATA/runs/dynasolver_s32_robocfd4d_base/seed_17" \
  --initialization from_scratch
```

---

## Multi-Baseline Suite (23 Baselines)

The unified training and rollout evaluation harness for all **23 RoboCFD-4D baselines** (`U-Net`, `DilResNet`, `LinearNO`, `MGN`, `AB-UPT`, `GNS`, `MSPT`, `DeepONet`, `P3D`, `GraphViT`, `BSMS`, `Transolver`, `FNO`, `PhysGTO`, `GNOT`, `Galerkin-Transformer`, `GAOT3D`, `CNO`, `DPOT`, `GINO`, `GAT`, `MWT`, `UNO`, plus `Persistence`) lives in [`baselines/`](baselines/README.md).

---

## Repository Layout

```text
├── assets/             # README teaser GIF, architecture & RAPT training diagrams
├── baselines/          # Unified 23-baseline suite, vendor fetcher, tests & SHA-256 catalog
├── configs/            # Flagship RoboCFD-4D Base/Mini (52x18x34) & legacy grid18/24 YAML configs
├── docs/               # Data schema (DATA.md) & dataset split specifications
├── dynasolver/         # Core models, spatio-temporal layers, portable data loaders & Loss C
├── figures/paper/      # Paper ablation figures
├── scripts/            # Train, rollout eval, ModelScope checkpoint downloader, toy demo & plots
└── tests/              # Unit tests (synthetic HDF5 fixtures & portable manifest resolution)
```

---

## Citation

If you find **DynaSolver** or **RoboCFD-4D** useful in your research, please cite:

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

## Acknowledgments

Spatial blocks build on the [Transolver](https://github.com/thuml/Transolver) / GeoPT lineage, and fast physical tokenization builds on Transolver-3. The vendored MSPT baseline derives from [MSPT](https://github.com/pedrocurvo/mspt) (Apache-2.0); see [NOTICE](NOTICE) and [`baselines/metadata/source_lock.json`](baselines/metadata/source_lock.json) for full third-party attribution.

## License

MIT — Copyright (c) 2026 Rui Qian et al.  
Vendored MSPT retains its upstream Apache-2.0 license under `dynasolver/vendor/mspt/LICENSE`.
