#!/usr/bin/env bash
set -euo pipefail

MODE="${MODE:-eval}"
DATA_DIR="${DATA_DIR:-./data}"
CKPT_DIR="${CKPT_DIR:-${DATA_DIR}/checkpoints/baselines/galerkin_transformer}"
OUT_DIR="${OUT_DIR:-./runs/baselines/galerkin_transformer}"

export PYTHONPATH="${PWD}/baselines/src:${PWD}/baselines/compat:${PYTHONPATH:-}"

if [ "${MODE}" = "train" ]; then
  python -u baselines/scripts/train_surface_point_persistent.py \
  --model galerkin_transformer \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/manifest.json" \
  --normalizer "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --output-dir "${OUT_DIR}" \
  --epochs 200 --batch-size 4 --seed 17 \
  "$@"
else
  python -u baselines/scripts/eval_rollout.py \
  --arm galerkin_transformer \
  --run-dir "${CKPT_DIR}" \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --normalizer "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --checkpoint checkpoint_best_rollout.pt \
  --split test --metric-space nondim \
  --output-dir "${OUT_DIR}" \
  "$@"
fi
