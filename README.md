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
- **Turnkey Open-Source Ecosystem:** Full DynaSolver code, unified **23-baseline suite** ([`baselines/`](baselines/README.md)), **RoboCFD-4D** dataset ([ModelScope](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)), **24 verified pretrained checkpoints** ([`Made-QianRui/Dynasolver_Baselines`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)) in a clean two-folder layout (`dynasolver/` & `baselines/`), and a 30-second zero-download CPU smoke demo.

## Release Status

- [x] Core DynaSolver architecture (`surface_volume_latent` & `unified_latent`), RAPT training, balanced nondim Rel-$L_2$ loss, and unit test suite
- [x] **[RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)** dataset on ModelScope (`processed/52_18_34/base`, `mini`, and `raw` 23 articulated robot descriptions)
- [x] Unified **23-baseline** training & rollout evaluation suite ([`baselines/`](baselines/README.md)) + pinned upstream vendor lock
- [x] **Pretrained Model Zoo** at **[Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)** (`dynasolver/` + `baselines/<arm>/`, **594 MB total** weights-only plain PyTorch checkpoints) with SHA-256 verification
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

## Main Results & Pretrained Model Zoo (RoboCFD-4D Base)

Full-rollout relative $L_2$ errors (%) in nondimensional space on **RoboCFD-4D Base** (Table 2 of the paper; 84 test trajectories, 50 frames, $31{,}824$ points; lower is better; $\text{Mean } L_2 = \tfrac{1}{2}(\text{Avg. Vel} + \text{Avg. Pre})$). **Bold** = best learned method; <u>underlined</u> = second-best; *Persistence* is excluded from ranking.

Every learned row links directly to its exact **weights-only pretrained checkpoint** (verified bit-for-bit against the reported Table 2 rollout evaluation) hosted on ModelScope International at **[Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)** (`dynasolver/` & `baselines/<arm>/`, **594 MB total**; SHA-256 digests in [`baselines/metadata/checkpoints.json`](baselines/metadata/checkpoints.json)):

| Method | Vel@1 ↓ | Vel@18 ↓ | Vel@48 ↓ | Pre@18 ↓ | Pre@48 ↓ | Avg. Vel ↓ | Avg. Pre ↓ | **Mean $L_2$ ↓** | Params | Checkpoint (ModelScope) |
|--------|:-------:|:--------:|:--------:|:--------:|:--------:|:----------:|:----------:|:----------------:|:------:|-------------------------|
| UNO | 12.32 | 29.47 | 260.75 | 74.21 | 1183.27 | 55.86 | 188.72 | 122.29 | 1.55M | [`uno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/uno/checkpoint_best_rollout.pt) (11.5 MB) |
| MWT | 9.02 | 44.46 | 75.29 | 67.12 | 75.48 | 50.08 | 65.19 | 57.64 | 2.91M | [`mwt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mwt/checkpoint_best_rollout.pt) (21.0 MB) |
| GAT | 13.06 | 37.12 | 47.39 | 76.46 | 84.51 | 38.52 | 75.07 | 56.80 | 1.08M | [`gat`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gat/checkpoint_best_rollout.pt) (4.1 MB) |
| GINO | 28.80 | 33.15 | 35.81 | 79.99 | 83.49 | 33.58 | 80.00 | 56.79 | 13.79M | [`gino`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gino/checkpoint_best_rollout.pt) (103.4 MB) |
| DPOT | 11.96 | 29.84 | 56.63 | 64.15 | 104.77 | 35.79 | 74.29 | 55.04 | 3.88M | [`dpot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dpot/checkpoint_best_rollout.pt) (14.8 MB) |
| CNO | 9.70 | 35.14 | 39.05 | 72.47 | 78.18 | 34.29 | 70.19 | 52.24 | 9.76M | [`cno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/cno/checkpoint_best_rollout.pt) (37.3 MB) |
| GAOT | 17.65 | 32.15 | 38.51 | 69.34 | 77.55 | 32.50 | 69.30 | 50.90 | 11.25M | [`gaot3d`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gaot3d/checkpoint_best_rollout.pt) (43.0 MB) |
| Galerkin-Transformer | 11.32 | 24.16 | 32.49 | 63.71 | 99.12 | 25.68 | 72.36 | 49.02 | 0.32M | [`gk_transformer`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gk_transformer/checkpoint_best_rollout.pt) (1.2 MB) |
| GNOT | 11.01 | 27.20 | 52.05 | 63.21 | 75.53 | 34.40 | 63.02 | 48.71 | 0.55M | [`gnot`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gnot/checkpoint_best_rollout.pt) (2.2 MB) |
| PhysGTO | 8.10 | 24.04 | 26.05 | 64.69 | 74.12 | 23.57 | 64.40 | 43.98 | 2.41M | [`physgto`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/physgto/checkpoint_best_rollout.pt) (9.2 MB) |
| FNO | 9.59 | 25.22 | 33.30 | 59.23 | 68.73 | 26.10 | 59.07 | 42.58 | 13.33M | [`fno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/fno/checkpoint_best_rollout.pt) (101.5 MB) |
| Transolver | 10.51 | 22.81 | 27.35 | 62.06 | 71.64 | 23.28 | 61.79 | 42.53 | 1.51M | [`transolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/transolver/checkpoint_best_rollout.pt) (5.8 MB) |
| BSMS | 7.33 | 23.89 | 29.74 | 56.74 | 70.12 | 24.17 | 57.35 | 40.76 | 0.58M | [`bsms`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/bsms/checkpoint_best_rollout.pt) (2.2 MB) |
| GraphViT | 5.80 | 23.89 | 27.75 | 56.20 | 65.97 | 23.66 | 57.05 | 40.36 | 10.75M | [`graphvit`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/graphvit/checkpoint_best_rollout.pt) (41.0 MB) |
| P3D | 7.99 | 25.94 | 32.09 | 54.05 | 57.50 | 26.41 | 53.27 | 39.84 | 11.46M | [`p3d`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/p3d/checkpoint_best_rollout.pt) (44.0 MB) |
| DeepONet | 20.06 | 22.62 | 23.86 | 57.84 | 58.18 | 22.64 | 56.86 | 39.75 | 3.50M | [`deeponet_official`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/deeponet_official/checkpoint_best_rollout.pt) (13.4 MB) |
| MSPT | 7.28 | 23.30 | 27.27 | 55.80 | 66.76 | 23.14 | 56.34 | 39.74 | 4.76M | [`mspt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mspt/checkpoint_best_rollout.pt) (18.2 MB) |
| GNS | <u>5.43</u> | 24.07 | 27.89 | 53.88 | 62.89 | 23.40 | 53.11 | 38.26 | 2.35M | [`gns_radius`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/gns_radius/checkpoint_best_rollout.pt) (9.1 MB) |
| AB-UPT | 17.67 | 23.20 | 24.03 | 55.15 | 54.28 | 23.00 | 53.44 | 38.22 | 8.79M | [`abupt`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/abupt/checkpoint_best_rollout.pt) (33.6 MB) |
| MGN | **4.90** | 22.24 | 27.31 | 53.76 | 67.52 | 22.22 | 53.83 | 38.02 | 2.33M | [`mgn_radius`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/mgn_radius/checkpoint_best_rollout.pt) (9.0 MB) |
| LinearNO | 10.37 | <u>21.15</u> | <u>22.51</u> | 56.45 | 59.55 | <u>20.81</u> | 55.16 | 37.99 | 3.33M | [`linearno`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/linearno/checkpoint_best_rollout.pt) (12.8 MB) |
| DilResNet | 7.16 | 23.55 | 24.98 | 51.94 | <u>51.90</u> | 22.57 | 49.52 | 36.05 | 2.33M | [`dilresnet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/dilresnet/checkpoint_best_rollout.pt) (8.9 MB) |
| U-Net | 5.58 | 22.60 | 23.94 | <u>49.83</u> | 53.39 | 21.33 | <u>48.12</u> | <u>34.73</u> | 3.60M | [`unet`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/baselines/unet/checkpoint_best_rollout.pt) (13.8 MB) |
| Persistence *(ref.)* | *11.90* | *23.49* | *24.61* | *56.58* | *66.16* | *23.09* | *59.09* | *41.09* | — | — *(non-parametric)* |
| **DynaSolver (Ours)** | 9.96 | **18.45** | **19.24** | **43.41** | **45.50** | **18.20** | **43.33** | **30.76** | **8.62M** | [`dynasolver`](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines/resolve/master/dynasolver/checkpoint_best_rollout.pt) (33.0 MB) |

<details>
<summary><b>Full Per-Horizon Breakdown — All 15 Columns (Paper Table 2: Steps 1, 8, 18, 28, 38, 48)</b></summary>

| Method | V@1 | V@8 | V@18 | V@28 | V@38 | V@48 | P@1 | P@8 | P@18 | P@28 | P@38 | P@48 | Avg. Vel | Avg. Pre | **Mean $L_2$** |
|--------|:---:|:---:|:----:|:----:|:----:|:----:|:---:|:---:|:----:|:----:|:----:|:----:|:--------:|:--------:|:--------------:|
| UNO | 12.32 | 22.51 | 29.47 | 35.94 | 51.52 | 260.75 | 29.52 | 52.59 | 74.21 | 85.21 | 137.06 | 1183.27 | 55.86 | 188.72 | 122.29 |
| MWT | 9.02 | 24.04 | 44.46 | 57.03 | 68.85 | 75.29 | 25.45 | 51.44 | 67.12 | 70.48 | 74.73 | 75.48 | 50.08 | 65.19 | 57.64 |
| GAT | 13.06 | 28.77 | 37.12 | 42.82 | 46.09 | 47.39 | 33.55 | 66.14 | 76.46 | 78.32 | 83.87 | 84.51 | 38.52 | 75.07 | 56.80 |
| GINO | 28.80 | 31.57 | 33.15 | 34.31 | 35.13 | 35.81 | 69.96 | 76.58 | 79.99 | 81.09 | 82.44 | 83.49 | 33.58 | 80.00 | 56.79 |
| DPOT | 11.96 | 24.87 | 29.84 | 36.57 | 45.10 | 56.63 | 34.02 | 61.40 | 64.15 | 75.59 | 87.57 | 104.77 | 35.79 | 74.29 | 55.04 |
| CNO | 9.70 | 30.14 | 35.14 | 37.11 | 38.11 | 39.05 | 28.37 | 60.34 | 72.47 | 75.59 | 77.73 | 78.18 | 34.29 | 70.19 | 52.24 |
| GAOT | 17.65 | 26.01 | 32.15 | 35.21 | 36.96 | 38.51 | 44.57 | 58.54 | 69.34 | 72.85 | 76.85 | 77.55 | 32.50 | 69.30 | 50.90 |
| Galerkin-Transformer | 11.32 | 21.35 | 24.16 | 27.04 | 29.50 | 32.49 | 35.49 | 56.79 | 63.71 | 74.85 | 87.08 | 99.12 | 25.68 | 72.36 | 49.02 |
| GNOT | 11.01 | 21.15 | 27.20 | 37.74 | 46.11 | 52.05 | 29.27 | 50.78 | 63.21 | 66.09 | 72.86 | 75.53 | 34.40 | 63.02 | 48.71 |
| PhysGTO | 8.10 | 20.84 | 24.04 | 25.70 | 25.88 | 26.05 | 28.29 | 53.70 | 64.69 | 69.07 | 72.69 | 74.12 | 23.57 | 64.40 | 43.98 |
| FNO | 9.59 | 19.98 | 25.22 | 28.27 | 30.62 | 33.30 | 29.45 | 48.49 | 59.23 | 62.95 | 66.83 | 68.73 | 26.10 | 59.07 | 42.58 |
| Transolver | 10.51 | 20.06 | 22.81 | 24.73 | 25.97 | 27.35 | 28.84 | 49.81 | 62.06 | 65.30 | 70.37 | 71.64 | 23.28 | 61.79 | 42.53 |
| BSMS | 7.33 | 19.36 | 23.89 | 26.27 | 28.15 | 29.74 | 24.95 | 45.64 | 56.74 | 59.81 | 67.77 | 70.12 | 24.17 | 57.35 | 40.76 |
| GraphViT | 5.80 | 19.71 | 23.89 | 26.06 | 27.05 | 27.75 | 23.77 | 53.06 | 56.20 | 60.28 | 62.13 | 65.97 | 23.66 | 57.05 | 40.36 |
| P3D | 7.99 | 20.75 | 25.94 | 29.07 | 30.88 | 32.09 | 25.92 | 46.31 | 54.05 | 56.78 | 58.45 | 57.50 | 26.41 | 53.27 | 39.84 |
| DeepONet | 20.06 | 21.87 | 22.62 | 22.76 | 23.02 | 23.86 | 48.17 | 54.32 | 57.84 | 57.21 | 58.68 | 58.18 | 22.64 | 56.86 | 39.75 |
| MSPT | 7.28 | 19.27 | 23.30 | 25.13 | 26.29 | 27.27 | 22.63 | 45.56 | 55.80 | 61.32 | 64.34 | 66.76 | 23.14 | 56.34 | 39.74 |
| GNS | <u>5.43</u> | 18.83 | 24.07 | 25.85 | 26.95 | 27.89 | <u>22.34</u> | 43.98 | 53.88 | 56.04 | 60.59 | 62.89 | 23.40 | 53.11 | 38.26 |
| AB-UPT | 17.67 | 21.67 | 23.20 | 23.98 | 23.94 | 24.03 | 40.18 | 51.14 | 55.15 | 54.40 | 55.47 | 54.28 | 23.00 | 53.44 | 38.22 |
| MGN | **4.90** | **17.07** | 22.24 | 24.83 | 26.19 | 27.31 | **21.72** | 43.67 | 53.76 | 56.27 | 61.80 | 67.52 | 22.22 | 53.83 | 38.02 |
| LinearNO | 10.37 | 19.20 | <u>21.15</u> | <u>21.95</u> | <u>22.29</u> | <u>22.51</u> | 27.87 | 48.79 | 56.45 | 57.88 | 60.68 | 59.55 | <u>20.81</u> | 55.16 | 37.99 |
| DilResNet | 7.16 | 19.60 | 23.55 | 24.55 | 24.88 | 24.98 | 25.02 | 44.07 | 51.94 | 52.46 | 53.25 | <u>51.90</u> | 22.57 | 49.52 | 36.05 |
| U-Net | 5.58 | <u>17.30</u> | 22.60 | 23.86 | 24.02 | 23.94 | 22.67 | **40.94** | <u>49.83</u> | <u>51.74</u> | <u>53.19</u> | 53.39 | 21.33 | <u>48.12</u> | <u>34.73</u> |
| Persistence *(ref.)* | *11.90* | *23.19* | *23.49* | *23.82* | *23.81* | *24.61* | *35.04* | *61.84* | *56.58* | *61.72* | *60.71* | *66.16* | *23.09* | *59.09* | *41.09* |
| **DynaSolver (Ours)** | 9.96 | 17.39 | **18.45** | **18.95** | **19.16** | **19.24** | 23.81 | <u>41.14</u> | **43.41** | **44.79** | **46.41** | **45.50** | **18.20** | **43.33** | **30.76** |

</details>

### Download & Verify Checkpoints

All 24 checkpoints are stored as plain PyTorch weights-only tensors (no optimizer bloat or custom pickle dependencies; loadable directly via `torch.load`).

```bash
export DYNASOLVER_DATA=/path/to/your/data_root
pip install modelscope

# List all 24 checkpoints, verified Mean L2, parameter counts, and sizes
python scripts/download_checkpoints.py --list

# Download & SHA-256 verify flagship DynaSolver (33.0 MB) -> $DYNASOLVER_DATA/checkpoints/dynasolver/
python scripts/download_checkpoints.py --model dynasolver --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"

# Download specific baselines (or pass --all for DynaSolver + all 23 baselines, 594 MB total)
python scripts/download_checkpoints.py --model unet dilresnet linearno mgn_radius --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"
```

<details>
<summary>Alternative: Direct <code>modelscope download</code> CLI (note international endpoint)</summary>

> **Important:** Both `RoboCFD-4D` and `Dynasolver_Baselines` are hosted on **ModelScope International (`www.modelscope.ai`)**. Set `MODELSCOPE_ENDPOINT=https://www.modelscope.ai` when using the `modelscope` CLI or SDK.

```bash
# Flagship DynaSolver (33.0 MB)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --model Made-QianRui/Dynasolver_Baselines \
  --include "dynasolver/*" \
  --local_dir "$DYNASOLVER_DATA/checkpoints"

# Single baseline (e.g., U-Net)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --model Made-QianRui/Dynasolver_Baselines \
  --include "baselines/unet/*" \
  --local_dir "$DYNASOLVER_DATA/checkpoints"
```

</details>

> For full 23-baseline training/evaluation commands and pinned upstream vendor commits, see [`baselines/README.md`](baselines/README.md).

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
  --run-dir "$DYNASOLVER_DATA/checkpoints/dynasolver" \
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

The unified training and rollout evaluation harness for all **23 RoboCFD-4D baselines** (`U-Net`, `DilResNet`, `LinearNO`, `MGN`, `AB-UPT`, `GNS`, `MSPT`, `DeepONet`, `P3D`, `GraphViT`, `BSMS`, `Transolver`, `FNO`, `PhysGTO`, `GNOT`, `Galerkin-Transformer`, `GAOT`, `CNO`, `DPOT`, `GINO`, `GAT`, `MWT`, `UNO`, plus `Persistence`) lives in [`baselines/`](baselines/README.md).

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
