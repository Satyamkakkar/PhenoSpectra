from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, measure


def segment_manual_threshold(
    image: np.ndarray,
    threshold: float,
    invert: bool = False,
) -> np.ndarray:
    """
    Create a binary mask using manual thresholding.

    Expected input image range: 0 to 1.
    """
    arr = np.asarray(image, dtype=np.float32)

    if invert:
        mask = arr < threshold
    else:
        mask = arr > threshold

    return mask.astype(bool)


def segment_otsu(
    image: np.ndarray,
    invert: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Create a binary mask using Otsu thresholding.

    Expected input image range: 0 to 1.

    Returns:
        mask, threshold
    """
    arr = np.asarray(image, dtype=np.float32)

    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=bool), 0.0

    threshold = float(filters.threshold_otsu(arr[finite]))

    if invert:
        mask = arr < threshold
    else:
        mask = arr > threshold

    return mask.astype(bool), threshold


def clean_mask(
    mask: np.ndarray,
    remove_small: bool = True,
    min_size: int = 500,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Clean binary mask using small-object removal and hole filling.
    """
    mask = np.asarray(mask).astype(bool)

    if remove_small:
        mask = morphology.remove_small_objects(mask, min_size=min_size)

    if fill_holes:
        mask = ndi.binary_fill_holes(mask)

    return mask.astype(bool)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected object in the mask.
    """
    mask = np.asarray(mask).astype(bool)

    labeled = measure.label(mask)

    if labeled.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    regions = measure.regionprops(labeled)
    largest_region = max(regions, key=lambda region: region.area)

    return (labeled == largest_region.label).astype(bool)

def exclude_border_columns(
    mask: np.ndarray,
    left_cols: int = 0,
    right_cols: int = 0,
) -> np.ndarray:
    """
    Force border columns to False.

    Useful when scanner edges / reference side regions create false positives.
    """
    mask = np.asarray(mask).astype(bool).copy()

    if left_cols > 0:
        mask[:, :left_cols] = False

    if right_cols > 0:
        mask[:, -right_cols:] = False

    return mask


def mask_summary(mask: np.ndarray) -> dict:
    """
    Return simple mask statistics.
    """
    mask = np.asarray(mask).astype(bool)

    total_pixels = int(mask.size)
    masked_pixels = int(mask.sum())
    mask_percentage = 100 * masked_pixels / total_pixels if total_pixels > 0 else 0

    return {
        "total_pixels": total_pixels,
        "masked_pixels": masked_pixels,
        "mask_percentage": float(mask_percentage),
    }


def make_mask_overlay(
    base_image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Create a clearer red overlay on top of a grayscale image.

    base_image should already be normalized to 0-1.
    """
    base = np.asarray(base_image, dtype=np.float32)
    base = np.clip(base, 0, 1)

    mask = np.asarray(mask).astype(bool)

    base_rgb = np.dstack([base, base, base])

    red_layer = np.zeros_like(base_rgb)
    red_layer[..., 0] = 1.0  # red

    overlay = base_rgb.copy()
    overlay[mask] = (1 - alpha) * base_rgb[mask] + alpha * red_layer[mask]

    return np.clip(overlay, 0, 1).astype(np.float32)