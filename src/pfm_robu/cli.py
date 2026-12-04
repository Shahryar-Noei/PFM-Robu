"""Command line entry points. Heavy model imports occur only for inference."""

import argparse
import json
import logging
from pathlib import Path

from pfm_robu.config import load_config
from pfm_robu.datasets.manifest import build_manifest
from pfm_robu.encoders.profiles import PROFILES, get_profile


def parser():
    p = argparse.ArgumentParser(description="Pathology embedding extraction with Otsu tissue masks")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="Show physical extraction and encoder profiles")
    doctor = sub.add_parser("doctor", help="Check local checkpoints and optional dependencies")
    doctor.add_argument("--models-dir", type=Path, default=Path("Models"))
    manifest = sub.add_parser("manifest", help="Create a normalized slide CSV")
    manifest.add_argument(
        "--dataset", required=True, choices=["camelyon17", "pcabiop", "pcabiop-isup", "par"]
    )
    manifest.add_argument("--root", type=Path, default=Path.cwd())
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--data-dir", type=Path, help="Override the raw slide dataset directory")
    for command in ["preprocess", "embed"]:
        c = sub.add_parser(command)
        c.add_argument("--config", type=Path, required=True)
        c.add_argument("--model", choices=list(PROFILES), required=True)
        c.add_argument("--mpp", type=float, help="Override extraction MPP; recorded in provenance")
        c.add_argument("--tile-size", type=int, help="Override physical extraction tile size")
        c.add_argument("--output-mode", choices=["cls", "cls+mean", "image"])
        c.add_argument(
            "--limit", type=int, help="Maximum input units (slides/files), for a smoke test"
        )
        c.add_argument("--allow-upsample", action="store_true")
        if command == "embed":
            c.add_argument("--device", default="cuda")
            c.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
            c.add_argument("--batch-size", type=int, default=32)
            c.add_argument("--max-tiles", type=int, help="First N tiles per unit; smoke tests only")
    agg = sub.add_parser("aggregate")
    agg.add_argument("--features", type=Path, required=True)
    agg.add_argument("--output", type=Path, required=True)
    agg.add_argument("--method", choices=["mean", "titan", "prism2"], default="mean")
    agg.add_argument("--models-dir", type=Path, default=Path("Models"))
    agg.add_argument("--device", default="cpu")
    return p


def doctor(models_dir):
    import importlib.util

    from pfm_robu.encoders.local import checkpoint_files

    models = {}
    for name, profile in PROFILES.items():
        try:
            models[name] = [str(p) for p in checkpoint_files(profile, models_dir)]
        except FileNotFoundError as e:
            models[name] = str(e)
    return {
        "models": models,
        "dependencies": {
            name: importlib.util.find_spec(name) is not None
            for name in ["torch", "torchvision", "timm", "transformers", "openslide", "pyarrow"]
        },
    }


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "models":
            print(json.dumps([p.as_dict() for p in PROFILES.values()], indent=2))
        elif args.command == "doctor":
            print(json.dumps(doctor(args.models_dir.resolve()), indent=2))
        elif args.command == "manifest":
            print(
                json.dumps(
                    build_manifest(
                        args.root.resolve(),
                        args.dataset,
                        args.output,
                        args.data_dir.resolve() if args.data_dir else None,
                    ),
                    indent=2,
                )
            )
        elif args.command == "aggregate":
            from pfm_robu.embeddings.slide import aggregate

            print(
                aggregate(
                    args.features.resolve(),
                    args.output.resolve(),
                    args.method,
                    args.models_dir.resolve(),
                    args.device,
                )
            )
        else:
            from pfm_robu.embeddings.pipeline import run

            config = load_config(args.config)
            profile = get_profile(args.model, args.mpp, args.tile_size, args.output_mode)
            kwargs = {"limit": args.limit, "allow_upsample": args.allow_upsample}
            if args.command == "embed":
                kwargs.update(
                    device=args.device,
                    precision=args.precision,
                    batch_size=args.batch_size,
                    max_tiles=args.max_tiles,
                )
            report, path = run(config, profile, args.command, **kwargs)
            print(
                json.dumps(
                    {
                        "successful_units": len(report["results"]),
                        "failed_units": len(report["failures"]),
                        "report": str(path),
                    },
                    indent=2,
                )
            )
            return 1 if report["failures"] else 0
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as e:
        logging.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
