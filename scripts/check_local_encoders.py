"""Opt-in real-weight smoke test: run from the repository root on a known RGB tile."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pfm_robu.encoders.local import LocalEncoder
from pfm_robu.encoders.profiles import PROFILES, get_profile

parser = argparse.ArgumentParser()
parser.add_argument("--image", type=Path, required=True)
parser.add_argument("--models-dir", type=Path, default=Path("Models"))
parser.add_argument("--device", default="cpu")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument(
    "--models",
    nargs="+",
    choices=list(PROFILES),
    default=["phikon-v2", "virchow2", "conch-v1.5", "uni2-h", "h-optimus-0"],
)
args = parser.parse_args()
torch.set_num_threads(args.threads)
with Image.open(args.image) as im:
    image = im.convert("RGB")
for name in args.models:
    start = time.monotonic()
    encoder = LocalEncoder(get_profile(name), args.models_dir, args.device)
    features = encoder([image])
    print(
        json.dumps(
            {
                "model": name,
                "shape": list(features.shape),
                "finite": bool(np.isfinite(features).all()),
                "seconds": time.monotonic() - start,
            }
        ),
        flush=True,
    )
    del encoder
    gc.collect()
