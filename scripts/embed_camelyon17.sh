#!/usr/bin/env bash
# Same 2,000 tissue centres per slide, model-native crops, all study patch encoders.
# --plan inspects inputs; --after-download PID waits for that downloader to exit.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PLAN=0
DOWNLOAD_PID=0
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --plan) PLAN=1; shift ;;
        --after-download)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "--after-download requires a positive PID" >&2; exit 2; }
            DOWNLOAD_PID="$2"
            shift 2
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ "$PLAN" == 1 && "$DOWNLOAD_PID" != 0 ]]; then
    echo "Use --plan or --after-download separately" >&2
    exit 2
fi
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    mapfile -t MODELS < <(.venv/bin/python -c '
import yaml
with open("configs/experiments/patch_embeddings.yaml") as stream:
    print("\n".join(yaml.safe_load(stream)["models"]))
')
fi

.venv/bin/python - "$PLAN" "$DOWNLOAD_PID" "${MODELS[@]}" <<'PY'
import csv
from pathlib import Path
import sys
import time
import yaml

from pfm_robu.config import load_config
from pfm_robu.encoders.local import checkpoint_files
from pfm_robu.encoders.profiles import get_profile

plan = bool(int(sys.argv[1]))
download_pid = int(sys.argv[2])
models = sys.argv[3:]
config = load_config("configs/datasets/camelyon17.yaml")
with config.path(config.dataset["shared_sampling"]["models_config"]).open() as stream:
    settings = yaml.safe_load(stream)["models"]
if len(set(models)) != len(models) or not set(models) <= settings.keys():
    raise SystemExit("Choose distinct models from the existing study registry")
with config.path(config.dataset["manifest"]).open() as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 250 or len({r["sample_id"] for r in rows}) != 250:
    raise SystemExit("Expected the prepared 250-slide CAMELYON17 cohort")
selection = config.path("Data/CAMELYON17/selected_slides_250.csv")
with selection.open() as stream:
    expected = {Path(r["filename"]).stem: int(r["size_bytes"]) for r in csv.DictReader(stream)}
if set(expected) != {r["sample_id"] for r in rows}:
    raise SystemExit("Manifest differs from the balanced 250-slide selection")
def missing_slides():
    return [r["sample_id"] for r in rows if not config.path(r["path"]).is_file()
            or config.path(r["path"]).stat().st_size != expected[r["sample_id"]]]


def process_identity(pid):
    try:
        # starttime prevents waiting on an unrelated process after PID reuse.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] in {"Z", "X"} else fields[19]


missing = missing_slides()
print(f"Slides ready by size: {len(rows) - len(missing)}/250; centres per slide: 2,000", flush=True)
print("Model              MPP   crop_px input_px field_um precision batch", flush=True)
for model in models:
    p = get_profile(model)
    checkpoint_files(p, config.models_dir)
    c = settings[model]
    print(f"{model:19s} {p.mpp:3.1f} {p.tile_size:7d} {p.input_size:8d} {p.field_um:8.1f} "
          f"{c['precision']:9s} {c['batch_size']:5d}", flush=True)
print(f"Planned patch embeddings: {len(rows) * 2000 * len(models):,}; no tile images saved.", flush=True)
if download_pid:
    identity = process_identity(download_pid)
    print(f"Waiting for downloader PID {download_pid}; polling every 30 seconds.", flush=True)
    previous = None
    while identity is not None and process_identity(download_pid) == identity:
        missing = missing_slides()
        if previous != len(missing):
            print(f"Download progress: {250 - len(missing)}/250 complete-size final slides.", flush=True)
            previous = len(missing)
        time.sleep(30)
    missing = missing_slides()
    print(f"Downloader exited; {250 - len(missing)}/250 slides ready.", flush=True)
    if missing:
        raise SystemExit("Download incomplete: extraction was not started. Resume the download first.")
if missing:
    print(f"Wait for the downloader to finish: {len(missing)} slides are missing/incomplete.", flush=True)
    if not plan:
        raise SystemExit(1)
PY

if [[ "$PLAN" == 1 ]]; then
    exit 0
fi
# Refresh availability metadata once, before creating shared coordinates.
.venv/bin/pfm-robu manifest --dataset camelyon17 --output manifests/camelyon17.csv
.venv/bin/pfm-robu preprocess --config configs/datasets/camelyon17.yaml --model "${MODELS[0]}"
for model in "${MODELS[@]}"; do
    read -r precision batch_size < <(.venv/bin/python - "$model" <<'PY'
import sys
import yaml
with open("configs/experiments/patch_embeddings.yaml") as stream:
    settings = yaml.safe_load(stream)["models"][sys.argv[1]]
print(settings["precision"], settings["batch_size"])
PY
)
    # GB10 shares CPU/GPU memory. Release clean WSI pages left by downloads or
    # the preceding encoder before loading the next model; no sudo/global flush.
    .venv/bin/python - <<'PYCACHE'
import csv
import os
from pfm_robu.config import load_config

config = load_config("configs/datasets/camelyon17.yaml")
if hasattr(os, "posix_fadvise"):
    with config.path(config.dataset["manifest"]).open() as stream:
        paths = [config.path(row["path"]) for row in csv.DictReader(stream)]
    for path in paths:
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    print(f"Released clean filesystem-cache pages for {len(paths)} WSI files.", flush=True)
PYCACHE
    echo "Extracting CAMELYON17 embeddings: $model"
    .venv/bin/pfm-robu embed --config configs/datasets/camelyon17.yaml \
        --model "$model" --device cuda --precision "$precision" --batch-size "$batch_size"
done
