# Data Layout & Schema (RoboCFD-4D)

- **Dataset (ModelScope International):** 👉 **[https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D](https://modelscope.ai/datasets/Made-QianRui/RoboCFD-4D)**
- **Pretrained Model Zoo (ModelScope International):** 👉 **[https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines](https://modelscope.ai/models/Made-QianRui/Dynasolver_Baselines)**

> **Important:** Both repositories are hosted on **ModelScope International (`www.modelscope.ai`)**. Always pass `MODELSCOPE_ENDPOINT=https://www.modelscope.ai` when downloading via CLI or Python SDK.

## Download from ModelScope

```bash
export DYNASOLVER_DATA=/path/to/your/data_root
pip install modelscope

# Download the Base split (368 trajectories: 216 train / 68 val / 84 test; 52x18x34, 50 frames)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/base/*" \
  --local_dir "$DYNASOLVER_DATA/RoboCFD-4D"

# Download the Mini split for fast ablations (112 trajectories: 72 train / 40 val)
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
modelscope download --dataset Made-QianRui/RoboCFD-4D \
  --include "processed/52_18_34/mini/*" \
  --local_dir "$DYNASOLVER_DATA/RoboCFD-4D"

# Download pretrained DynaSolver flagship + selected/all 23 baseline weights
python scripts/download_checkpoints.py --model dynasolver --verify \
  --out-dir "$DYNASOLVER_DATA/checkpoints"
```

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `DYNASOLVER_DATA` | Root directory for downloaded RoboCFD-4D data, runs, and checkpoints |
| `MODELSCOPE_ENDPOINT` | Set to `https://www.modelscope.ai` for ModelScope International downloads |
| `GEOPT_CHECKPOINT` | Optional GeoPT backbone weights (`.pt`) for `--initialization geopt_pretrained` |
| `DYNASOLVER_BASELINE_ROOT` | Optional override for `eval_waterlily20_baseline_rollout_vp.py` (defaults to bundled `baselines/`) |
| `PYTHON_BIN` | Optional Python interpreter override (defaults to `python`) |

## Directory Tree

```text
$DYNASOLVER_DATA/
├── RoboCFD-4D/
│   ├── processed/52_18_34/
│   │   ├── base/
│   │   │   ├── datasets/                  # 368 HDF5 trajectories (216 train / 68 val / 84 test)
│   │   │   ├── manifest.json              # One-step baseline manifest
│   │   │   ├── temporal_manifest.json     # DynaSolver temporal manifest
│   │   │   └── normalizer_train216.json   # Shared train-split normalizer
│   │   └── mini/
│   │       ├── datasets/                  # 112 ablation HDF5 trajectories (72 train / 40 val)
│   │       ├── manifest.json
│   │       ├── temporal_manifest.json
│   │       └── normalizer_train72.json
│   └── raw/                               # 23 articulated robot URDF / CFD descriptions
├── checkpoints/                           # Downloaded from Made-QianRui/Dynasolver_Baselines
│   ├── checkpoints.json
│   ├── dynasolver/
│   │   └── ours_s32/
│   │       ├── checkpoint_best_rollout.pt
│   │       ├── config.snapshot.yaml
│   │       ├── normalizer.json
│   │       └── run_manifest.json
│   ├── final_baselines/                   # 23 baselines (see baselines/metadata/checkpoints.json)
│   └── GeoPT_8layers.pt                   # optional
└── runs/
```

---

## Manifest JSON Schema & Portable Path Resolution

Every trajectory manifest validated by `data_provider.dynamic_cfd.load_trajectory_manifest` follows `schema_version: 1`:

```json
{
  "schema_version": 1,
  "trajectories": [
    {
      "trajectory_id": "g1_u6_yaw_p0",
      "robot": "g1",
      "split": "train",
      "hdf5_path": "datasets/g1/g1_u6_yaw_p0_g52x18x34.h5",
      "training_data_eligible": true,
      "point_bank_id": "grid52x18x34_n31824",
      "speed_m_per_s": 6.0,
      "sha256": "<64-char-hex-optional>"
    }
  ]
}
```

- `split`: one of `"train"`, `"validation"`, `"test"`.
- `hdf5_path`: relative to the manifest's parent directory, or absolute. If a published manifest records an absolute cluster path ending in `.../datasets/...` that does not exist locally, `load_trajectory_manifest` automatically falls back to resolving `datasets/...` relative to the manifest directory.
- Duplicate `trajectory_id` or duplicate resolved `hdf5_path` across splits is rejected automatically to prevent leakage.

---

## Trajectory HDF5 Schema

Each trajectory `.h5` file is validated by `data_provider.dynamic_cfd.validate_trajectory_hdf5`. For RoboCFD-4D (`52×18×34`), $T = 50$ frames, $N = 31{,}824$ fixed Eulerian query points, $C = 4$ state channels (`[u, v, w, p]`), and $K$ articulated robot links.

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `points_world_m` | `[N, 3]` | `float32` | Physical 3D coordinates (meters) |
| `query_xyz_normalized` | `[N, 3]` | `float32` | Normalized Eulerian grid coordinates $\mathbf{x}_i \in [-1, 1]^3$ |
| `times` | `[T]` | `float64` | Monotonic physical timestamps (seconds) |
| `state_raw` | `[T, N, 4]` | `float32` | Raw CFD state $Y_t = [u, v, w, p]$ (velocity + kinematic pressure) |
| `valid_mask` | `[T, N]` | `uint8` (0/1) | Validity mask $M_t^v$ (excludes invalid / out-of-domain cells) |
| `fluid_mask` | `[T, N]` | `uint8` (0/1) | Fluid-region mask (`1` = fluid, `0` = inside moving robot solid) |
| `surface_mask` | `[T, N]` | `uint8` (0/1) | Per-frame surface-associated cell indicator (dual surface/volume branch) |
| `sdf` | `[T, N]` | `float32` | Signed distance to the articulated robot surface at frame $t$ |
| `nearest_normal` | `[T, N, 3]` | `float32` | Outward unit normal at nearest robot surface point |
| `wall_velocity` | `[T-1, N, 3]` | `float32` | Prescribed boundary velocity over transition $t-1 \to t$ |
| `boundary_feat` | `[T-1, N, 8]` | `float32` | Boundary-evolution feature $b_{t-1\to t}$: `[sdf_{t-1}, Δsdf, wall_vel(3), fluid_{t-1}, fluid_t, Δt]` |
| `static_fx` | `[T, N, 11]` | `float32` | Spatial condition $c_t$: `[xyz_norm(3), sdf(1), normal(3), inflow_dir(3), speed_norm(1)]` |
| `loss_weight` | `[N]` | `float32` | Per-point loss weighting |
| `link_transform` | `[T, K, 4, 4]` | `float32` | Rigid link SE(3) transforms per frame |
| `link_velocity` | `[T-1, K, 6]` | `float32` | Link spatial twist `[linear(3), angular(3)]` per transition |

---

## Normalizer JSON

The 4-channel state normalizer applies per-trajectory speed-aware non-dimensionalization ($u,v,w \leftarrow \text{raw}/U_\infty$, $p \leftarrow (p - p_\infty)/U_\infty^2$) followed by z-score standardization fitted **strictly on the `train` split** over cells with `valid_mask & fluid_mask`.

- **Precomputed in RoboCFD-4D:** `normalizer_train216.json` (Base) and `normalizer_train72.json` (Mini) are bundled directly inside the ModelScope dataset (and duplicated inside the pretrained checkpoint directories).
- **Automatic fallback:** If `--normalizer-path` is omitted and `paths.normalizer` is unset, `scripts/train_temporal_cfd.py` fits `DynamicStateNormalizer` on the manifest's `train` split automatically.

For legacy `18×18×36` WaterLily20 (`11,664` points, 30 frames) split details, see [kinematic_claim_dataset.md](kinematic_claim_dataset.md).
