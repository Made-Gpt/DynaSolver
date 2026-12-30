#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./runs/baselines/persistence}"

export PYTHONPATH="${PWD}/baselines/src:${PWD}/baselines/compat:${PYTHONPATH:-}"

python -u baselines/scripts/eval_rollout.py \
  --arm persistence \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --normalizer "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --split test --metric-space nondim \
  --output-dir "${OUT_DIR}" \
  "$@"
