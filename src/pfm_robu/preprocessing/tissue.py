"""Deterministic Otsu thresholding of thumbnail HSV saturation, using NumPy."""

import numpy as np
from PIL import Image


def otsu_threshold(channel: np.ndarray) -> int:
    if channel.dtype != np.uint8 or channel.size == 0:
        raise ValueError("Otsu expects a nonempty uint8 channel")
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    count = np.cumsum(hist)
    weighted = np.cumsum(hist * np.arange(256))
    denom = count * (count[-1] - count)
    score = np.zeros(256)
    valid = denom > 0
    score[valid] = (weighted[-1] * count[valid] - weighted[valid] * count[-1]) ** 2
    score[valid] /= denom[valid]
    return int(np.argmax(score))


def tissue_mask(image: Image.Image, min_brightness: int = 0) -> tuple[np.ndarray, int]:
    hsv = np.asarray(image.convert("RGB").convert("HSV"))
    saturation = hsv[..., 1]
    if not 0 <= min_brightness < 255:
        raise ValueError("min_brightness must be in [0,255)")
    valid = hsv[..., 2] > min_brightness
    # Near-black scan padding can have arbitrary, high saturation after JPEG
    # compression/resampling. Exclude it before estimating Otsu, not just after.
    channel = saturation[valid] if min_brightness else saturation
    threshold = otsu_threshold(channel) if channel.size else 0
    # No learned segmenter, stain normalization or morphology is involved.
    return (saturation > threshold) & valid, threshold


def integral_mask(mask: np.ndarray) -> np.ndarray:
    return np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def tissue_fraction(integral, x, y, width, height, slide_dimensions) -> float:
    """Map a level-zero rectangle to a thumbnail, using each axis' actual scale."""
    sh, sw = integral.shape[0] - 1, integral.shape[1] - 1
    w0, h0 = slide_dimensions
    x1, y1 = int(np.floor(x * sw / w0)), int(np.floor(y * sh / h0))
    x2 = min(sw, int(np.ceil((x + width) * sw / w0)))
    y2 = min(sh, int(np.ceil((y + height) * sh / h0)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    total = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    return float(total / ((x2 - x1) * (y2 - y1)))
