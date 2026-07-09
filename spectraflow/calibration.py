from __future__ import annotations

import numpy as np

from spectraflow.io import HSICube, read_band, read_pixel_spectrum


def reference_band_to_target_shape(
    reference_band: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """
    Converts a white/dark reference band to match the sample band shape.

    Common HSI case:
        sample band shape: rows x cols
        reference band shape: ref_rows x cols

    We average the reference over ref_rows, giving one reference profile
    across columns, then broadcast it to the sample image height.

    This handles cases like:
        sample: 739 x 1024
        white/dark ref: 100 x 1024
    """
    ref = np.asarray(reference_band, dtype=np.float32)
    target_rows, target_cols = target_shape

    if ref.shape == target_shape:
        return ref

    if ref.ndim != 2:
        scalar = float(np.nanmean(ref))
        return np.full(target_shape, scalar, dtype=np.float32)

    ref_rows, ref_cols = ref.shape

    # Most common pushbroom case: reference has same columns but different rows.
    if ref_cols == target_cols:
        column_profile = np.nanmean(ref, axis=0).astype(np.float32)
        return np.tile(column_profile[None, :], (target_rows, 1))

    # Less common case: reference has same rows but different columns.
    if ref_rows == target_rows:
        row_profile = np.nanmean(ref, axis=1).astype(np.float32)
        return np.tile(row_profile[:, None], (1, target_cols))

    # Fallback: use scalar reference.
    scalar = float(np.nanmean(ref))
    return np.full(target_shape, scalar, dtype=np.float32)


def calibrate_band_arrays(
    sample_band: np.ndarray,
    white_band: np.ndarray,
    dark_band: np.ndarray,
    eps: float = 1e-6,
    clip_output: bool = True,
) -> np.ndarray:
    """
    Applies reflectance calibration to one band.

    Formula:
        reflectance = (sample - dark) / (white - dark)

    White and dark references are automatically reshaped/broadcasted
    to match the sample band.
    """
    sample = np.asarray(sample_band, dtype=np.float32)
    target_shape = sample.shape

    white = reference_band_to_target_shape(white_band, target_shape)
    dark = reference_band_to_target_shape(dark_band, target_shape)

    denominator = white - dark
    bad_pixels = np.abs(denominator) < eps

    denominator = np.where(bad_pixels, np.nan, denominator)

    calibrated = (sample - dark) / denominator
    calibrated = np.nan_to_num(calibrated, nan=0.0, posinf=0.0, neginf=0.0)

    if clip_output:
        calibrated = np.clip(calibrated, 0, 1)

    return calibrated.astype(np.float32)


def calibrate_cube_band(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
    band_index: int,
    clip_output: bool = True,
) -> np.ndarray:
    """
    Reads and calibrates one band from the sample cube.
    """
    sample_band = read_band(sample_cube, band_index)
    white_band = read_band(white_cube, band_index)
    dark_band = read_band(dark_cube, band_index)

    return calibrate_band_arrays(
        sample_band=sample_band,
        white_band=white_band,
        dark_band=dark_band,
        clip_output=clip_output,
    )


def calibrate_pixel_spectrum(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
    row: int,
    col: int,
    clip_output: bool = True,
) -> np.ndarray:
    """
    Calibrates one pixel spectrum.

    This reads one band at a time instead of loading the full cube.
    That keeps memory safer for large hyperspectral images.
    """
    rows, cols, bands = sample_cube.shape

    if row < 0 or row >= rows:
        raise IndexError(f"Invalid row {row}. Valid range: 0 to {rows - 1}")

    if col < 0 or col >= cols:
        raise IndexError(f"Invalid col {col}. Valid range: 0 to {cols - 1}")

    calibrated_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        calibrated_band = calibrate_cube_band(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=band_index,
            clip_output=clip_output,
        )
        calibrated_spectrum[band_index] = calibrated_band[row, col]

    return calibrated_spectrum


def calibration_summary(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
) -> dict:
    """
    Returns basic calibration compatibility information.
    """
    sample_rows, sample_cols, sample_bands = sample_cube.shape
    white_rows, white_cols, white_bands = white_cube.shape
    dark_rows, dark_cols, dark_bands = dark_cube.shape

    same_band_count = sample_bands == white_bands == dark_bands
    same_columns = sample_cols == white_cols == dark_cols

    return {
        "sample_shape": sample_cube.shape,
        "white_shape": white_cube.shape,
        "dark_shape": dark_cube.shape,
        "same_band_count": same_band_count,
        "same_columns": same_columns,
        "sample_bands": sample_bands,
        "white_bands": white_bands,
        "dark_bands": dark_bands,
    }


def check_calibration_compatibility(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
) -> None:
    """
    Raises an error if calibration inputs are clearly incompatible.
    """
    summary = calibration_summary(sample_cube, white_cube, dark_cube)

    if not summary["same_band_count"]:
        raise ValueError(
            "Sample, white reference, and dark reference do not have the same number of bands. "
            f"Got sample={summary['sample_bands']}, "
            f"white={summary['white_bands']}, dark={summary['dark_bands']}."
        )

    if not summary["same_columns"]:
        raise ValueError(
            "Sample, white reference, and dark reference do not have the same number of columns. "
            "This calibration function currently expects matching columns."
        )