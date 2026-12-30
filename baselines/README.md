# RoboCFD-4D baselines

Run all commands from the repository root after [installing DynaSolver and downloading Base](../README.md#dataset--checkpoints). `DATA_DIR` defaults to `./data`. All 23 learned models have a training and evaluation launcher under `scripts/baselines/`. Persistence holds the initial field fixed and needs no weights or upstream repository.

## Start with U-Net

```bash
python -m pip install -r baselines/requirements-unet.txt
python baselines/scripts/fetch_vendors.py --only realpdebench
python scripts/download_checkpoints.py --model unet

# Predict the first four steps of one Base test case on CPU
bash scripts/baselines/unet.sh --device cpu --max-test-trajs 1 --max-steps 4

# Evaluate the entire Base test split
bash scripts/baselines/persistence.sh
bash scripts/baselines/unet.sh
```

## Install the full suite

The following setup was tested on Linux with Python 3.11 and PyTorch 2.5.1. The extension wheels below are for **CPU evaluation**. For GPU runs, choose compatible builds of PyTorch, torchvision, the [PyG extensions](https://data.pyg.org/whl/) and [DGL](https://www.dgl.ai/pages/start.html) for the device. The package versions below assume PyTorch 2.5.x.

```bash
python -m pip install -r baselines/requirements.txt
python -m pip install --only-binary=:all: torch-scatter torch-cluster \
  -f https://data.pyg.org/whl/torch-2.5.0+cpu.html
python baselines/scripts/fetch_vendors.py
python scripts/download_checkpoints.py --all
```

The fetcher checks out the [pinned revisions](metadata/source_lock.json) under `baselines/vendor/` and applies the [3D GraphViT adapter patch](patches/graphvit_3d.patch). Use `--list` to inspect the sources or `--only` to fetch specific repositories. A mismatched checkout stops the fetch so local edits are preserved. Upstream code is subject to its own licenses.

| Launcher names | Upstream source for `--only` |
|---|---|
| `unet`, `deeponet`, `mwt`, `cno` | `realpdebench` |
| `fno`, `gino`, `uno` | `neuraloperator` |
| `graphvit` | `eagle_mesh_transformer` |
| `abupt` | `ab-upt` |
| `gaot` | `gaot-3d` |
| `dpot`, `gnot`, `linearno`, `mspt`, `p3d`, `physgto` | Same as launcher name |
| `bsms`, `dilresnet`, `galerkin_transformer`, `gat`, `gns`, `mgn`, `transolver` | Implemented in this repository |

## Evaluation protocols

Starting at frame 0, each method feeds predictions back for 49 steps. By default, errors are computed after reversing the training standardization, in nondimensional units. Velocity uses the three vector components together. Pressure is evaluated separately. Mean L2 is the arithmetic mean of the two relative errors averaged over steps and trajectories.

- `reported` reproduces the evaluation scripts behind the [reported table](../README.md#main-results--pretrained-model-zoo-robocfd-4d-base). DynaSolver scores valid fluid points with weights applied once to squared errors. The baseline scripts, including Persistence, use valid points and scale each residual and target by its weight before computing the norm. This squares the weights in the energy sums.
- `common` applies one rule to every method. For valid fluid points, it computes `sqrt(sum(w * error²) / sum(w * target²))` using the same target field and point weights. Use this mode for direct comparisons.
- `selection` replays validation scoring for a learned checkpoint. Both families apply weights inside the norm. DynaSolver uses valid fluid points. Baselines combine the volume and surface targets used during training. The GNS, MGN and PhysGTO trainers select on the joint error. The remaining trainers use the mean of velocity and pressure errors.

```bash
OUT_DIR=./runs/common/dynasolver bash scripts/dynasolver/eval_base.sh --protocol common
OUT_DIR=./runs/common/persistence bash scripts/baselines/persistence.sh --protocol common
OUT_DIR=./runs/common/unet bash scripts/baselines/unet.sh --protocol common
```

Each launcher writes `rollout_vp.json` with the protocol, mask, weighting, per-step errors and aggregate scores. Multiply `average.mean_rel_l2` by 100 to obtain the table percentage. `average.relative_l2_all` is the joint norm over all four channels. Use a separate `OUT_DIR` for each run to keep previous results.

## Training and resuming

```bash
# Check that the model and data can be loaded
MODE=train bash scripts/baselines/unet.sh --preflight-only

# Train, resume, then evaluate the selected checkpoint
MODE=train OUT_DIR=./runs/unet_train bash scripts/baselines/unet.sh
MODE=train OUT_DIR=./runs/unet_train bash scripts/baselines/unet.sh --resume
CKPT_DIR=./runs/unet_train OUT_DIR=./runs/unet_val \
  bash scripts/baselines/unet.sh --split validation --protocol selection
```

The [registry](configs/robocfd4d_base.yaml) maps launcher names to training scripts and checkpoints. To recompute the training statistics, run `python baselines/scripts/fit_normalizer.py --out ./runs/normalizer.json`. The fitter reads only the training split.
