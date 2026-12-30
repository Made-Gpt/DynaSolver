#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./runs/dynasolver_base}"

python -u -m dynasolver.train \
  --config configs/robocfd4d_base.yaml \
  --manifest "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/temporal_manifest.json" \
  --normalizer-path "${DATA_DIR}/RoboCFD-4D/processed/52_18_34/base/normalizer_train216.json" \
  --output-dir "${OUT_DIR}" \
  --initialization from_scratch \
  "$@"
