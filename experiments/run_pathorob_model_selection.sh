#!/usr/bin/env bash
# Score existing frozen probes; use benchmark_metrics explicitly to prepare new probes.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source .venv/bin/activate

CONFIG="${1:-configs/experiments/patch_model_selection.yaml}"
EXTRA_ARGS=()
if [[ -n "${2:-}" ]]; then
  EXTRA_ARGS+=(--reuse-selection-run "$2")
fi
if python -c '
import sys
from experiments.model_selection.workflow import read_config
sys.exit(0 if read_config(sys.argv[1]).get("input_run") else 1)
' "$CONFIG"; then
  python -m experiments.model_selection run --config "$CONFIG" "${EXTRA_ARGS[@]}"
else
  python -m experiments.benchmark_metrics run --config "$CONFIG" "${EXTRA_ARGS[@]}"
fi
