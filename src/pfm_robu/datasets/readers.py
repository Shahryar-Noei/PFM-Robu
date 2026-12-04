"""Stream source images and preserve biological labels and acquisition pairing."""

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from pfm_robu.embeddings.storage import file_identity


@dataclass
class Unit:
    id: str
    path: Path
    metadata: dict = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)

    def identity(self):
        return {
            "id": self.id,
            "metadata": self.metadata,
            "files": [file_identity(p) for p in (self.files or [self.path])],
        }


def units(config):
    ds = config.dataset
    kind = ds["kind"]
    if kind == "wsi":
        with config.path(ds["manifest"]).open() as f:
            rows = list(csv.DictReader(f))
        ids = [r["sample_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate sample_id values in WSI manifest")
        for row in rows:
            yield Unit(row["sample_id"], config.path(row["path"]), row)
    else:
        root = config.path(ds["path"])
        if kind == "pathorob":
            for path in sorted(root.rglob("*.parquet")):
                yield Unit(str(path.relative_to(root)), path)
        elif kind == "plism":
            for path in sorted(root.glob("*.h5")):
                acquisition = path.name.removesuffix(".tif.h5")
                yield Unit(acquisition, path, {"acquisition": acquisition})
        else:
            for slide in sorted(root.glob("slide_*")):
                scanners = sorted({p.stem for p in slide.glob("sample_*/*.jpg")})
                for scanner in scanners:
                    images = sorted(slide.glob(f"sample_*/{scanner}.jpg"))
                    yield Unit(
                        f"{slide.name}/{scanner}",
                        slide,
                        {"slide_id": slide.name, "scanner": scanner},
                        images,
                    )


def existing_tiles(unit: Unit, kind: str):
    if kind == "plism":
        with h5py.File(unit.path, "r") as f:
            for key in sorted(f.keys()):
                match = re.fullmatch(r"tile_(\d+)_(\d+)_(\d+)", key)
                if not match or not isinstance(f[key], h5py.Dataset):
                    raise ValueError(f"Unsupported PLISM tile key: {key}")
                value = f[key][()]
                if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
                    raise ValueError(f"Expected uint8 HWC RGB PLISM tile: {key}")
                level, x, y = map(int, match.groups())
                yield (
                    Image.fromarray(value),
                    {
                        **unit.metadata,
                        "sample_id": f"{unit.id}/{key}",
                        "pair_id": key,
                        "deepzoom_level": level,
                        "tile_x": x,
                        "tile_y": y,
                        "coordinate_space": "deepzoom_tile_index",
                    },
                )
    elif kind == "scorpion":
        for path in unit.files:
            with Image.open(path) as image:
                image = image.convert("RGB")
            pair = f"{unit.metadata['slide_id']}/{path.parent.name}"
            yield (
                image,
                {
                    **unit.metadata,
                    "pair_id": pair,
                    "sample_id": f"{pair}/{path.stem}",
                    "path": str(path),
                },
            )
    elif kind == "pathorob":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(unit.path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                raw = row.pop("image")
                if raw.get("bytes") is not None:
                    source = io.BytesIO(raw["bytes"])
                elif raw.get("path"):
                    source = unit.path.parent / raw["path"]
                else:
                    raise ValueError("Parquet image has neither bytes nor path")
                with Image.open(source) as image:
                    image = image.convert("RGB")
                row["sample_id"] = f"{row['slide_id']}/{row['patch_id']}"
                yield image, row
    else:
        raise ValueError(f"Not an existing-tile dataset: {kind}")


def prepare_existing(image, record, profile, source_mpp, policy):
    """Never invent source MPP or silently fabricate a larger physical field."""
    record = dict(record)
    record.update(
        {
            "source_width": image.width,
            "source_height": image.height,
            "source_mpp": source_mpp,
            "tile_policy": policy,
        }
    )
    if policy == "preserve":
        # Preserve the complete source crop. Encoder transforms may resize it;
        # no claim is made that this reproduces the native WSI extraction recipe.
        return image, record
    if policy != "physical" or source_mpp is None or source_mpp <= 0:
        raise ValueError("Physical tile policy requires a known positive dataset.source_mpp")
    extent = round(profile.field_um / source_mpp)
    if min(image.size) < extent:
        raise ValueError(
            f"Source tile {image.size} cannot supply {profile.field_um:g} um field "
            f"({extent}px at source MPP). Use explicit preserve policy for benchmark tiles."
        )
    left, top = (image.width - extent) // 2, (image.height - extent) // 2
    record["crop_box_source"] = [left, top, left + extent, top + extent]
    return image.crop((left, top, left + extent, top + extent)).resize(
        (profile.tile_size, profile.tile_size), Image.Resampling.LANCZOS
    ), record
