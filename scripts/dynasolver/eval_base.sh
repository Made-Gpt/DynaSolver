#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
CKPT_DIR="${CKPT_DIR:-${DATA_DIR}/checkpoints/dynasolver}"
OUT_DIR="${OUT_DIR:-./runs/eval_dynasolver}"

python -u -m dynasolver.eval \
  --run-dir "${CKPT_DIR}" \
  --checkpoint checkpoint_best_rollout.pt \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --split test \
  --metric-space nondim \
  --output-dir "${OUT_DIR}" \
  --label dynasolver \
  "$@"
