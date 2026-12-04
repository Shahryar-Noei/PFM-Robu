#!/usr/bin/env bash
# Embed every pre-tiled PathoROB patch; optional arguments select specific encoders.
# H0-mini is excluded by default. This script never downloads model weights.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source .venv/bin/activate

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(uni2-h phikon-v2 conch-v1.5 h-optimus-0 virchow2 genbio-pathfm kaiko-vitb8)
fi

for model in "${MODELS[@]}"; do
  printf '\nRunning %s on PathoROB\n' "$model"
  pfm-robu embed \
    --config configs/datasets/pathorob.yaml \
    --model "$model" \
    --device cuda
done
