from __future__ import annotations

import numpy as np

from spectraflow.io import HSICube, read_band


def normalize_for_display(
    image: np.ndarray,
    lower_percentile: float = 2,
    upper_percentile: float = 98,
) -> np.ndarray:
    """
    Normalizes image to 0-1 for display.

    Percentile normalization is safer than min-max because HSI bands often
    contain outliers, hot pixels, or saturated values.
    """
    arr = np.asarray(image, dtype=np.float32)

    finite = np.isfinite(arr)

    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)

    valid = arr[finite]

    low = np.percentile(valid, lower_percentile)
    high = np.percentile(valid, upper_percentile)

    if high <= low:
        return np.zeros_like(arr, dtype=np.float32)

    norm = (arr - low) / (high - low)
    norm = np.clip(norm, 0, 1)

    return norm.astype(np.float32)


def make_pseudo_rgb(
    cube: HSICube,
    rgb_bands: tuple[int, int, int],
) -> np.ndarray:
    """
    Creates pseudo-RGB image from three selected bands.

    Returns:
        rows x cols x 3 image normalized to 0-1.
    """
    r_idx, g_idx, b_idx = rgb_bands

    r = normalize_for_display(read_band(cube, r_idx))
    g = normalize_for_display(read_band(cube, g_idx))
    b = normalize_for_display(read_band(cube, b_idx))

    rgb = np.dstack([r, g, b])
    return rgb.astype(np.float32)