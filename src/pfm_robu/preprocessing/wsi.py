"""OpenSlide reader with explicit MPP provenance and native-level geometry."""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from .tissue import integral_mask, tissue_fraction, tissue_mask


@dataclass(frozen=True)
class Geometry:
    mpp_x: float
    mpp_y: float
    mpp_source: str
    target_mpp: float
    tile_size: int
    width_lv0: int
    height_lv0: int
    level: int
    downsample: float
    read_width: int
    read_height: int

    def as_dict(self):
        return asdict(self)


def resolve_mpp(properties: dict, override=None) -> tuple[float, float, str]:
    if override is not None:
        values = (override, override) if np.isscalar(override) else override
        x, y = map(float, values)
        source = "manifest_override"
    else:
        try:
            x = float(properties["openslide.mpp-x"])
            y = float(properties["openslide.mpp-y"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("Slide MPP missing/invalid; supply mpp_x and mpp_y in manifest") from e
        source = "openslide_metadata"
    if not np.isfinite([x, y]).all() or min(x, y) <= 0:
        raise ValueError(f"Invalid MPP: {(x, y)}")
    return x, y, source


def make_geometry(slide, profile, override=None, allow_upsample=False) -> Geometry:
    x, y, source = resolve_mpp(slide.properties, override)
    target = profile.mpp
    if target < max(x, y) * 0.99 and not allow_upsample:
        raise ValueError("Target MPP exceeds native resolution; explicitly allow upsampling")
    # Use the coarsest pyramid level that still resolves both physical axes.
    candidates = [
        (i, float(ds))
        for i, ds in enumerate(slide.level_downsamples)
        if x * ds <= target * 1.001 and y * ds <= target * 1.001
    ]
    level, ds = candidates[-1] if candidates else (0, 1.0)
    w = max(1, round(profile.field_um / x))
    h = max(1, round(profile.field_um / y))
    return Geometry(
        x,
        y,
        source,
        target,
        profile.tile_size,
        w,
        h,
        level,
        ds,
        max(1, round(w / ds)),
        max(1, round(h / ds)),
    )


def select_coordinates(slide, geometry, thumbnail_size=2048, min_tissue=0.5):
    thumb = slide.get_thumbnail((thumbnail_size, thumbnail_size)).convert("RGB")
    mask, threshold = tissue_mask(thumb)
    integral = integral_mask(mask)
    width, height = slide.dimensions
    coords, fractions = [], []
    # Complete tiles only: no padding or partial edge patches, no overlap.
    for y in range(0, height - geometry.height_lv0 + 1, geometry.height_lv0):
        for x in range(0, width - geometry.width_lv0 + 1, geometry.width_lv0):
            fraction = tissue_fraction(
                integral, x, y, geometry.width_lv0, geometry.height_lv0, slide.dimensions
            )
            if fraction >= min_tissue:
                coords.append((x, y))
                fractions.append(fraction)
    return (
        np.asarray(coords, dtype=np.int64).reshape(-1, 2),
        np.asarray(fractions, dtype=np.float32),
        thumb,
        mask,
        threshold,
    )


def read_tile(slide, coord, geometry) -> Image.Image:
    region = slide.read_region(
        tuple(map(int, coord)), geometry.level, (geometry.read_width, geometry.read_height)
    ).convert("RGBA")
    background = Image.new("RGBA", region.size, (255, 255, 255, 255))
    background.alpha_composite(region)
    return background.convert("RGB").resize(
        (geometry.tile_size, geometry.tile_size), Image.Resampling.LANCZOS
    )


def open_slide(path):
    try:
        import openslide
    except ImportError as e:
        raise RuntimeError('Install WSI support: pip install -e ".[wsi]"') from e
    return openslide.OpenSlide(str(path))


def select_shared_centres(integral, dimensions, geometries, *, count, spacing_um, min_tissue, seed):
    """Sample unique, model-independent level-zero centres without replacement.

    Every model's physical crop must fit inside the slide and satisfy the same
    Otsu tissue threshold. Crops may overlap; no labels or tumour masks are used.
    """
    if count < 1 or spacing_um <= 0 or not 0 < min_tissue <= 1:
        raise ValueError("Invalid shared sampling settings")
    if not geometries:
        raise ValueError("Shared sampling requires model geometries")
    width, height = dimensions
    first = next(iter(geometries.values()))
    step_x = max(1, round(spacing_um / first.mpp_x))
    step_y = max(1, round(spacing_um / first.mpp_y))
    left = max(g.width_lv0 // 2 for g in geometries.values())
    right = max(g.width_lv0 - g.width_lv0 // 2 for g in geometries.values())
    top = max(g.height_lv0 // 2 for g in geometries.values())
    bottom = max(g.height_lv0 - g.height_lv0 // 2 for g in geometries.values())
    xx, yy = np.meshgrid(
        np.arange(left, width - right + 1, step_x, dtype=np.int64),
        np.arange(top, height - bottom + 1, step_y, dtype=np.int64),
    )
    centres = np.column_stack((xx.ravel(), yy.ravel()))
    minimum = np.ones(len(centres), dtype=np.float64)
    mask_height, mask_width = np.asarray(integral.shape) - 1
    for geometry in geometries.values():
        x = centres[:, 0] - geometry.width_lv0 // 2
        y = centres[:, 1] - geometry.height_lv0 // 2
        x1 = np.floor(x * mask_width / width).astype(np.int64)
        y1 = np.floor(y * mask_height / height).astype(np.int64)
        x2 = np.minimum(mask_width, np.ceil((x + geometry.width_lv0) * mask_width / width)).astype(
            np.int64
        )
        y2 = np.minimum(
            mask_height, np.ceil((y + geometry.height_lv0) * mask_height / height)
        ).astype(np.int64)
        total = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
        area = (x2 - x1) * (y2 - y1)
        fraction = np.divide(total, area, out=np.zeros(len(total), dtype=float), where=area > 0)
        minimum = np.minimum(minimum, fraction)
    eligible = np.flatnonzero(minimum >= min_tissue)
    if len(eligible) < count:
        raise ValueError(
            f"Only {len(eligible)} shared tissue centres qualify; need {count}. "
            "No centres duplicated and no per-model substitution performed."
        )
    indices = np.random.default_rng(seed).choice(eligible, size=count, replace=False)
    # Spatial ordering improves WSI read locality and is identical for all models.
    indices = indices[np.lexsort((centres[indices, 0], centres[indices, 1]))]
    return centres[indices], minimum[indices].astype(np.float32), len(eligible)
