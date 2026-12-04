"""Separate tissue/coordinate preparation from resumable feature extraction."""

import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
import yaml
from PIL import Image

from pfm_robu.config import RunConfig
from pfm_robu.datasets.readers import existing_tiles, prepare_existing, units
from pfm_robu.encoders.profiles import get_profile
from pfm_robu.preprocessing.tissue import integral_mask, tissue_fraction, tissue_mask
from pfm_robu.preprocessing.wsi import (
    Geometry,
    make_geometry,
    open_slide,
    read_tile,
    select_shared_centres,
)

from .storage import (
    append_batch,
    atomic_h5,
    canonical,
    completed,
    file_identity,
    fingerprint,
    safe_name,
)

LOG = logging.getLogger(__name__)


def software_identity():
    package = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(package)): p.read_text() for p in sorted(package.rglob("*.py"))}
    versions = {}
    for name in [
        "pfm-robu",
        "numpy",
        "Pillow",
        "h5py",
        "openslide-python",
        "torch",
        "torchvision",
        "timm",
        "transformers",
    ]:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    return {"source_sha256": fingerprint(sources), "versions": versions}


def _override(row):
    x, y = row.get("mpp_x"), row.get("mpp_y")
    if bool(x) != bool(y):
        raise ValueError("MPP override requires both mpp_x and mpp_y")
    return (float(x), float(y)) if x else None


def prepare_wsi(config, unit, profile, allow_upsample=False):
    source = unit.identity()
    with open_slide(unit.path) as slide:
        geometry = make_geometry(slide, profile, _override(unit.metadata), allow_upsample)
        sampling = config.dataset.get("shared_sampling")
        geometries = None
        if sampling:
            if "models_config" in sampling:
                with config.path(sampling["models_config"]).open() as stream:
                    model_names = sorted(yaml.safe_load(stream)["models"])
            else:
                model_names = sorted(sampling["models"])
            profiles = {name: get_profile(name) for name in model_names}
            if profile.name not in profiles or profile != profiles[profile.name]:
                raise ValueError("Shared sampling requires an included model's unmodified profile")
            geometries = {
                name: make_geometry(slide, p, _override(unit.metadata), allow_upsample)
                for name, p in profiles.items()
            }
        provenance = {
            "stage": "coords",
            "source": source,
            "geometry": (
                {name: g.as_dict() for name, g in geometries.items()}
                if geometries
                else geometry.as_dict()
            ),
            "sampling": sampling,
            "coordinate_anchor": "centre" if sampling else "top_left",
            "tissue": config.tissue,
            "software": software_identity(),
        }
        path = (
            config.output
            / config.dataset["name"]
            / "coords"
            / fingerprint(provenance)[:16]
            / f"{safe_name(unit.id)}.h5"
        )
        if completed(path, fingerprint(provenance)):
            return path
        tissue_prov = {
            "stage": "otsu-saturation",
            "source": file_identity(unit.path),
            "thumbnail_size": config.tissue["thumbnail_size"],
            "min_brightness": config.tissue.get("min_brightness", 0),
            "software": software_identity(),
        }
        tissue_path = (
            config.output
            / config.dataset["name"]
            / "tissue"
            / f"{safe_name(unit.id)}-{fingerprint(tissue_prov)[:12]}.h5"
        )
        if not completed(tissue_path, fingerprint(tissue_prov)):
            size = config.tissue["thumbnail_size"]
            thumb = slide.get_thumbnail((size, size)).convert("RGB")
            mask, threshold = tissue_mask(
                thumb, min_brightness=config.tissue.get("min_brightness", 0)
            )
            with atomic_h5(tissue_path, tissue_prov) as f:
                f.create_dataset("thumbnail", data=np.asarray(thumb), compression="gzip")
                f.create_dataset("mask", data=mask, compression="gzip")
                f.attrs["otsu_threshold"] = threshold
            Image.fromarray(mask.astype(np.uint8) * 255).save(tissue_path.with_suffix(".png"))
        with h5py.File(tissue_path) as f:
            integral = integral_mask(f["mask"][:])
        candidate_count = None
        if sampling:
            seed = int(fingerprint({"seed": sampling["seed"], "slide": unit.id})[:16], 16)
            coords, fractions, candidate_count = select_shared_centres(
                integral,
                slide.dimensions,
                geometries,
                count=sampling["count"],
                spacing_um=sampling["spacing_um"],
                min_tissue=config.tissue["min_tissue"],
                seed=seed,
            )
        else:
            coords, fractions = [], []
            width, height = slide.dimensions
            for y in range(0, height - geometry.height_lv0 + 1, geometry.height_lv0):
                for x in range(0, width - geometry.width_lv0 + 1, geometry.width_lv0):
                    fraction = tissue_fraction(
                        integral, x, y, geometry.width_lv0, geometry.height_lv0, slide.dimensions
                    )
                    if fraction >= config.tissue["min_tissue"]:
                        coords.append((x, y))
                        fractions.append(fraction)
        with atomic_h5(path, provenance) as f:
            f.create_dataset("coords", data=np.asarray(coords, dtype=np.int64).reshape(-1, 2))
            f.create_dataset("tissue_fraction", data=np.asarray(fractions, dtype=np.float32))
            f.attrs["coordinate_anchor"] = "centre" if sampling else "top_left"
            if geometries:
                f.attrs["geometries"] = canonical(
                    {name: g.as_dict() for name, g in geometries.items()}
                )
                f.attrs["eligible_centres"] = candidate_count
            else:
                f.attrs["geometry"] = canonical(geometry.as_dict())
            f.attrs["slide_dimensions"] = slide.dimensions
            f.attrs["tissue_path"] = str(tissue_path)
    return path


def _wsi_images(unit, coords, geometry, coordinate_anchor="top_left", read_workers=1):
    with open_slide(unit.path) as slide:

        def read_one(item):
            index, coord = item
            corner = np.asarray(coord, dtype=np.int64).copy()
            if coordinate_anchor == "centre":
                corner -= (geometry.width_lv0 // 2, geometry.height_lv0 // 2)
            return (
                read_tile(slide, corner, geometry),
                {
                    **unit.metadata,
                    "slide_id": unit.id,
                    "sample_id": f"{unit.id}/{index}",
                    "x": int(coord[0]),
                    "y": int(coord[1]),
                    "coordinate_space": "level0",
                    "coordinate_anchor": coordinate_anchor,
                    "crop_x": int(corner[0]),
                    "crop_y": int(corner[1]),
                },
            )

        if read_workers < 1:
            raise ValueError("read_workers must be positive")
        if read_workers == 1:
            yield from map(read_one, enumerate(coords))
        else:
            # OpenSlide reads are thread-safe. Bound prefetch memory and preserve
            # the common coordinate order regardless of worker completion order.
            with ThreadPoolExecutor(max_workers=read_workers) as pool:
                items = iter(enumerate(coords))
                pending = deque(
                    pool.submit(read_one, item) for item in islice(items, 2 * read_workers)
                )
                while pending:
                    yield pending.popleft().result()
                    item = next(items, None)
                    if item is not None:
                        pending.append(pool.submit(read_one, item))


def extract_unit(config, unit, profile, encoder, max_tiles=None, allow_upsample=False):
    kind = config.dataset["kind"]
    coords, geometry = None, None
    coord_path = None
    coordinate_anchor = None
    if config.dataset.get("shared_sampling") and max_tiles is not None:
        raise ValueError("Use shared_sampling.count, not --max-tiles, for shared-centre extraction")
    if kind == "wsi":
        coord_path = prepare_wsi(config, unit, profile, allow_upsample)
        with h5py.File(coord_path) as f:
            coords = f["coords"][:]
            coordinate_anchor = f.attrs.get("coordinate_anchor", "top_left")
            if coordinate_anchor == "centre":
                geometry = Geometry(**json.loads(f.attrs["geometries"])[profile.name])
            else:
                geometry = Geometry(**json.loads(f.attrs["geometry"]))
        if max_tiles is not None:
            coords = coords[:max_tiles]
        stream = _wsi_images(
            unit, coords, geometry, coordinate_anchor, config.dataset.get("read_workers", 1)
        )
    else:
        policy = config.dataset.get("tile_policy", "physical")
        if policy not in {"physical", "preserve"}:
            raise ValueError("tile_policy must be physical or preserve")
        if policy == "preserve":
            LOG.warning(
                "%s: preserving source crop; native model field of view is not asserted", unit.id
            )
        source = existing_tiles(unit, kind)
        stream = (
            prepare_existing(image, record, profile, config.dataset.get("source_mpp"), policy)
            for image, record in source
        )
    if max_tiles is not None:
        stream = islice(stream, max_tiles)
    provenance = {
        "stage": "embeddings",
        "dataset": config.dataset,
        "source": unit.identity(),
        "profile": profile.as_dict(),
        "encoder": encoder.identity(),
        "geometry": geometry.as_dict() if geometry else None,
        "coord_file": file_identity(coord_path) if coord_path else None,
        "coordinate_anchor": coordinate_anchor,
        "max_tiles": max_tiles,
        "software": software_identity(),
    }
    run_settings = {
        "profile": profile.as_dict(),
        "max_tiles": max_tiles,
        "encoder": encoder.identity(),
        "software": provenance["software"],
        "dataset": config.dataset,
        "tissue": config.tissue,
    }
    path = (
        config.output
        / config.dataset["name"]
        / "embeddings"
        / f"{profile.name}-{fingerprint(run_settings)[:12]}"
        / f"{safe_name(unit.id)}.h5"
    )
    if completed(path, fingerprint(provenance)):
        return {"path": str(path), "status": "reused"}
    with atomic_h5(path, provenance) as f:
        images, records = [], []
        for image, record in stream:
            images.append(image)
            records.append(record)
            if len(images) == encoder.batch_size:
                append_batch(f, encoder(images), records)
                images, records = [], []
        if images:
            append_batch(f, encoder(images), records)
        if "features" not in f:
            f.create_dataset("features", shape=(0, profile.dim), dtype="float32")
            f.create_dataset("records", shape=(0,), dtype=h5py.string_dtype("utf-8"))
            f.attrs["empty_reason"] = "No eligible tissue tiles"
        if coords is not None:
            if len(coords) != len(f["features"]):
                raise ValueError("Coordinates and features must have the same number of rows")
            f.create_dataset("coords", data=coords)
            f.attrs["coordinate_anchor"] = coordinate_anchor
            f.attrs["geometry"] = canonical(geometry.as_dict())
        count = len(f["features"])
        f.attrs["count"] = count
    return {"path": str(path), "status": "written" if count else "empty", "tiles": count}


def run(
    config: RunConfig,
    profile,
    stage,
    *,
    limit=None,
    max_tiles=None,
    device="cuda",
    precision="fp32",
    batch_size=32,
    allow_upsample=False,
    encoder=None,
):
    if limit is not None and limit < 1 or max_tiles is not None and max_tiles < 1:
        raise ValueError("Limits must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if stage == "preprocess" and config.dataset["kind"] != "wsi":
        raise ValueError("Preprocess is only for raw WSIs; existing tiles go directly to embed")
    selected = list(islice(units(config), limit)) if limit else list(units(config))
    if not selected:
        raise ValueError("No input units found; check the dataset configuration")
    if stage == "embed" and encoder is None:
        from pfm_robu.encoders.local import LocalEncoder

        encoder = LocalEncoder(profile, config.models_dir, device, precision)
    if encoder is not None:
        encoder.batch_size = batch_size
    report = {
        "stage": stage,
        "dataset": config.dataset["name"],
        "model": profile.name,
        "results": [],
        "failures": [],
    }
    for index, unit in enumerate(selected, 1):
        LOG.info("[%d/%d] %s", index, len(selected), unit.id)
        try:
            if stage == "preprocess":
                result = {"path": str(prepare_wsi(config, unit, profile, allow_upsample))}
            else:
                result = extract_unit(config, unit, profile, encoder, max_tiles, allow_upsample)
            report["results"].append({"unit": unit.id, **result})
        except Exception as e:
            LOG.exception("Failed %s", unit.id)
            report["failures"].append({"unit": unit.id, "error": f"{type(e).__name__}: {e}"})
    reports = config.output / config.dataset["name"] / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"{stage}-{profile.name}-{fingerprint(report)[:12]}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report, report_path
