"""Mean pooling and local TITAN/PRISM2 slide representations."""

import json
from pathlib import Path

import h5py
import numpy as np

from pfm_robu.encoders.local import load_local_module, load_state

from .pipeline import software_identity
from .storage import atomic_h5, completed, file_identity, fingerprint


def validate_slide_input(f, method):
    if not f.attrs.get("complete", False):
        raise ValueError("Feature file is incomplete")
    p = json.loads(f.attrs["provenance"])
    if p["dataset"]["kind"] != "wsi":
        raise ValueError("Slide aggregation requires a single raw-WSI feature file")
    if not len(f["features"]):
        raise ValueError("Cannot aggregate an empty slide")
    profile = p["profile"]
    if method in {"titan", "prism2"}:
        encoder = "conch-v1.5" if method == "titan" else "virchow2"
        tile = 512 if method == "titan" else 224
        if profile["name"] != encoder or profile["tile_size"] != tile or profile["mpp"] != 0.5:
            raise ValueError(f"{method} requires {encoder}, {tile}px tiles, 0.5 MPP")
        if p.get("max_tiles") is not None or p["dataset"].get("shared_sampling"):
            raise ValueError(
                "Slide foundation models require full-slide features, not a tile limit"
            )
    return p


def aggregate(
    feature_path: Path, output: Path, method="mean", models_dir=Path("Models"), device="cpu"
):
    files = []
    if method == "titan":
        directory = models_dir / "TITAN"
        files = [
            directory / name
            for name in [
                "model.safetensors",
                "config.json",
                "configuration_titan.py",
                "vision_transformer.py",
            ]
        ]
    elif method == "prism2":
        directory = models_dir / "PRISM2"
        files = sorted(
            p for p in directory.iterdir() if p.suffix in {".json", ".py", ".safetensors"}
        )
        if not any(p.suffix == ".safetensors" for p in files):
            raise FileNotFoundError(f"PRISM2 weights are missing: {directory}")
    provenance = {
        "stage": "slide",
        "source": file_identity(feature_path),
        "method": method,
        "weights": [file_identity(p) for p in files],
        "device": device,
        "software": software_identity(),
    }
    if completed(output, fingerprint(provenance)):
        return output
    with h5py.File(feature_path) as f:
        p = validate_slide_input(f, method)
        if method == "mean":
            total = np.zeros(f["features"].shape[1], dtype=np.float64)
            for start in range(0, len(f["features"]), 4096):
                total += f["features"][start : start + 4096].sum(0, dtype=np.float64)
            embedding = (total / len(f["features"])).astype(np.float32)
        else:
            import torch

            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            features = torch.from_numpy(f["features"][:]).to(device)
            if method == "titan":
                cfg_module = load_local_module(directory, "configuration_titan.py")
                module = load_local_module(directory, "vision_transformer.py")
                config = json.loads((directory / "config.json").read_text())["vision_config"]
                model = module.build_vision_tower(cfg_module.TitanVisionConfig(**config))
                state = load_state(directory / "model.safetensors")
                state = {
                    k.removeprefix("vision_encoder."): v
                    for k, v in state.items()
                    if k.startswith("vision_encoder.")
                }
                model.load_state_dict(state, strict=True)
                model.to(device).eval().requires_grad_(False)
                geometry = json.loads(f.attrs["geometry"])
                # TITAN needs grid coordinates. Normalize axes independently to
                # preserve the grid even with anisotropic native pixel spacing.
                coords = f["coords"][:].copy()
                coords[:, 0] //= geometry["width_lv0"]
                coords[:, 1] //= geometry["height_lv0"]
                coords = torch.from_numpy(coords).to(device)
                with torch.inference_mode():
                    result = model(features.unsqueeze(0), coords.unsqueeze(0), 1, no_proj=True)
            else:
                from transformers import AutoModel, AutoProcessor

                if p["profile"]["output"] == "cls+mean":
                    features = features[:, :1280]
                if features.shape[1] != 1280:
                    raise ValueError("PRISM2 requires 1280-dimensional Virchow2 CLS tokens")
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                model = AutoModel.from_pretrained(
                    directory,
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    attn_implementation="eager",
                )
                processor = AutoProcessor.from_pretrained(
                    directory, local_files_only=True, trust_remote_code=True
                )
                model.to(device).eval().requires_grad_(False)
                batch = processor(tile_embeddings=[features.to(dtype)]).to(device)
                with torch.inference_mode():
                    result = model.get_base_embedding(**batch)
            embedding = result.float().cpu().numpy().reshape(-1)
        if not np.isfinite(embedding).all():
            raise ValueError("Non-finite slide embedding")
    with atomic_h5(output, provenance) as f:
        f.create_dataset("embedding", data=embedding)
        f.attrs["source_provenance"] = json.dumps(p)
    return output
