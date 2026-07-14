from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spectraflow.io import HSICube, read_band
from spectraflow.calibration import calibrate_cube_band


def _validate_mask(cube: HSICube, mask: np.ndarray) -> np.ndarray:
    """
    Validate mask before spectrum extraction.
    """
    mask = np.asarray(mask).astype(bool)

    rows, cols, _ = cube.shape

    if mask.shape != (rows, cols):
        raise ValueError(
            f"Mask shape {mask.shape} does not match cube spatial shape {(rows, cols)}."
        )

    if mask.sum() == 0:
        raise ValueError("Mask contains zero pixels. Cannot extract spectrum.")

    return mask


def extract_masked_mean_spectrum(
    cube: HSICube,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Extract mean spectrum from masked pixels.

    Reads one band at a time for memory safety.
    """
    mask = _validate_mask(cube, mask)

    _, _, bands = cube.shape
    mean_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        band = read_band(cube, band_index)
        mean_spectrum[band_index] = float(np.nanmean(band[mask]))

    return mean_spectrum


def extract_masked_std_spectrum(
    cube: HSICube,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Extract standard deviation spectrum from masked pixels.

    Reads one band at a time for memory safety.
    """
    mask = _validate_mask(cube, mask)

    _, _, bands = cube.shape
    std_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        band = read_band(cube, band_index)
        std_spectrum[band_index] = float(np.nanstd(band[mask]))

    return std_spectrum


def extract_calibrated_masked_mean_spectrum(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
    mask: np.ndarray,
    clip_output: bool = True,
) -> np.ndarray:
    """
    Extract mean spectrum from masked pixels after calibration.

    Calibration is applied one band at a time:
        reflectance = (sample - dark) / (white - dark)
    """
    mask = _validate_mask(sample_cube, mask)

    _, _, bands = sample_cube.shape
    mean_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        calibrated_band = calibrate_cube_band(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=band_index,
            clip_output=clip_output,
        )
        mean_spectrum[band_index] = float(np.nanmean(calibrated_band[mask]))

    return mean_spectrum


def extract_calibrated_masked_std_spectrum(
    sample_cube: HSICube,
    white_cube: HSICube,
    dark_cube: HSICube,
    mask: np.ndarray,
    clip_output: bool = True,
) -> np.ndarray:
    """
    Extract standard deviation spectrum from masked pixels after calibration.
    """
    mask = _validate_mask(sample_cube, mask)

    _, _, bands = sample_cube.shape
    std_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        calibrated_band = calibrate_cube_band(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=band_index,
            clip_output=clip_output,
        )
        std_spectrum[band_index] = float(np.nanstd(calibrated_band[mask]))

    return std_spectrum


def spectrum_to_dataframe(
    cube: HSICube,
    mean_spectrum: np.ndarray,
    std_spectrum: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Convert extracted spectrum into a clean dataframe.
    """
    bands = len(mean_spectrum)

    data = {
        "band_index": np.arange(bands),
        "mean_intensity": mean_spectrum,
    }

    if cube.wavelengths is not None and len(cube.wavelengths) == bands:
        data["wavelength_nm"] = cube.wavelengths

    df = pd.DataFrame(data)

    if std_spectrum is not None:
        df["std_intensity"] = std_spectrum

    column_order = ["band_index"]

    if "wavelength_nm" in df.columns:
        column_order.append("wavelength_nm")

    column_order.append("mean_intensity")

    if "std_intensity" in df.columns:
        column_order.append("std_intensity")

    return df[column_order]


def save_spectrum_csv(
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save spectrum dataframe to CSV.
    """
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    return output_path