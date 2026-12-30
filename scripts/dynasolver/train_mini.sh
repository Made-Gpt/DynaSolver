#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./runs/dynasolver_mini}"

python -u -m dynasolver.train \
  --config configs/robocfd4d_mini.yaml \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/mini/temporal_manifest.json" \
  --normalizer-path "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/mini/normalizer_train72.json" \
  --output-dir "${OUT_DIR}" \
  --initialization from_scratch \
  "$@"
