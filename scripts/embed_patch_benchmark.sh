#!/usr/bin/env bash
# All eight active patch tasks; completed features/chunks are skipped.
# Optional encoder names select a subset. H-optimus-1 is excluded.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    # Keep the panel in one place; adding a configured model preserves old caches.
    mapfile -t MODELS < <(python -c '
import yaml
with open("configs/experiments/patch_embeddings.yaml") as handle:
    print("\n".join(yaml.safe_load(handle)["models"]))
')
fi
for model in "${MODELS[@]}"; do
    if [[ "$model" == musk ]]; then
        # Fetch only the pinned architecture, not weights or training packages.
        python -m pfm_robu.encoders.sources --models-dir Models
        if ! python -c 'import fairscale' >/dev/null 2>&1; then
            python -m pip install --no-deps fairscale==0.4.13
        fi
    fi
done

# Check all inputs and cache compatibility before the first model is loaded.
python -m experiments.benchmark_embeddings --models "${MODELS[@]}" --plan
for model in "${MODELS[@]}"; do
    # Fresh process per encoder releases all GPU memory between models.
    python -m experiments.benchmark_embeddings --models "$model"
done
