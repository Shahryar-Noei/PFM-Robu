"""Smoke-test CUDA kernels and local PFM inference, including mixed precision."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from pfm_robu.encoders.local import LocalEncoder
from pfm_robu.encoders.profiles import get_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("Models"))
    parser.add_argument("--report", type=Path, default=Path("outputs/validation/gpu-smoke.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in PyTorch {torch.__version__}")
    report = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "compiled_architectures": torch.cuda.get_arch_list(),
        "results": [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    torch.manual_seed(0)
    matrix = torch.randn(128, 128)
    gpu_matrix = matrix.cuda()
    torch.testing.assert_close(
        (gpu_matrix @ gpu_matrix.T).cpu(), matrix @ matrix.T, rtol=1e-4, atol=1e-4
    )
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device="cuda")
    scores = torch.tensor([0.9, 0.8], device="cuda")
    assert torchvision.ops.nms(boxes, scores, 0.5).cpu().tolist() == [0]
    torch.cuda.synchronize()
    report["kernel_checks"] = ["CUDA matrix multiplication", "torchvision CUDA NMS"]
    save()
    with Image.open(args.image) as im:
        image = im.convert("RGB")
    for name in ["phikon-v2", "virchow2", "conch-v1.5", "uni2-h", "h-optimus-0"]:
        encoder = LocalEncoder(get_profile(name), args.models_dir, "cuda")
        baseline = None
        for precision in ["fp32", "fp16", "bf16"]:
            encoder.precision = precision
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            features = encoder([image, image])
            torch.cuda.synchronize()
            if not np.isfinite(features).all():
                raise ValueError(f"{name}/{precision}: non-finite output")
            if baseline is None:
                baseline = features.copy()
            cosine = float(
                np.dot(features[0], baseline[0])
                / (np.linalg.norm(features[0]) * np.linalg.norm(baseline[0]))
            )
            if cosine < 0.99:
                raise ValueError(f"{name}/{precision}: cosine vs FP32 is {cosine}")
            result = {
                "model": name,
                "precision": precision,
                "shape": list(features.shape),
                "finite": True,
                "cosine_vs_fp32": cosine,
                "seconds": round(time.monotonic() - start, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            }
            report["results"].append(result)
            save()
            print(json.dumps(result), flush=True)
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
    report["passed"] = True
    save()
    print(f"All CUDA smoke tests passed; report: {args.report}")


if __name__ == "__main__":
    main()
