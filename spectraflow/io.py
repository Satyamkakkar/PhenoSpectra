from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

import numpy as np
import spectral as spy


@dataclass
class HSICube:
    """
    Lightweight object representing a hyperspectral cube.

    Important:
    This does NOT load the full cube into RAM.
    It stores the Spectral Python image object and reads data on demand.
    """
    hdr_path: Path
    image: object
    shape: tuple[int, int, int]
    metadata: dict
    wavelengths: Optional[np.ndarray]
    interleave: Optional[str]
    dtype: Optional[str]


def _parse_wavelengths(metadata: dict) -> Optional[np.ndarray]:
    """
    Extract wavelength values from ENVI metadata if available.

    ENVI wavelength fields can appear as a list or a string like:
    {440.8, 445.6, 450.3, ...}
    """
    if metadata is None:
        return None

    value = None

    for key in metadata.keys():
        if key.lower() == "wavelength":
            value = metadata[key]
            break

    if value is None:
        return None

    if isinstance(value, list):
        raw_items = value
    else:
        value_str = str(value)
        value_str = value_str.replace("{", "").replace("}", "")
        raw_items = value_str.split(",")

    wavelengths = []

    for item in raw_items:
        item = str(item).strip()
        match = re.search(r"[-+]?\d*\.?\d+", item)
        if match:
            wavelengths.append(float(match.group()))

    if len(wavelengths) == 0:
        return None

    return np.array(wavelengths, dtype=np.float32)


def open_hsi(hdr_path: str | Path) -> HSICube:
    """
    Opens an ENVI hyperspectral cube using the .hdr file.

    This function intentionally does not load the whole cube into memory.
    """
    hdr_path = Path(hdr_path).expanduser().resolve()

    if not hdr_path.exists():
        raise FileNotFoundError(f"HDR file not found: {hdr_path}")

    if hdr_path.suffix.lower() != ".hdr":
        raise ValueError(f"Expected a .hdr file, got: {hdr_path}")

    image = spy.open_image(str(hdr_path))

    shape = tuple(image.shape)
    metadata = dict(image.metadata)
    wavelengths = _parse_wavelengths(metadata)

    interleave = metadata.get("interleave", None)
    dtype = metadata.get("data type", None)

    return HSICube(
        hdr_path=hdr_path,
        image=image,
        shape=shape,
        metadata=metadata,
        wavelengths=wavelengths,
        interleave=interleave,
        dtype=str(dtype) if dtype is not None else None,
    )


def estimate_float32_cube_size_mb(cube: HSICube) -> float:
    """
    Estimates memory if the full cube were loaded as float32.
    We do not necessarily load it; this is only for safety reporting.
    """
    rows, cols, bands = cube.shape
    bytes_required = rows * cols * bands * np.dtype(np.float32).itemsize
    return bytes_required / (1024 ** 2)


def validate_band_index(cube: HSICube, band_index: int) -> int:
    rows, cols, bands = cube.shape

    if band_index < 0 or band_index >= bands:
        raise IndexError(
            f"Band index {band_index} is invalid. Valid range: 0 to {bands - 1}"
        )

    return int(band_index)


def validate_pixel(cube: HSICube, row: int, col: int) -> tuple[int, int]:
    rows, cols, bands = cube.shape

    if row < 0 or row >= rows:
        raise IndexError(f"Row {row} is invalid. Valid range: 0 to {rows - 1}")

    if col < 0 or col >= cols:
        raise IndexError(f"Column {col} is invalid. Valid range: 0 to {cols - 1}")

    return int(row), int(col)


def read_band(cube: HSICube, band_index: int) -> np.ndarray:
    """
    Reads one band as a 2D array.

    This is safe for large cubes because it only reads one band.
    """
    band_index = validate_band_index(cube, band_index)
    band = cube.image.read_band(band_index)
    return np.asarray(band, dtype=np.float32)


def read_pixel_spectrum(cube: HSICube, row: int, col: int) -> np.ndarray:
    """
    Reads spectrum for one pixel.
    """
    row, col = validate_pixel(cube, row, col)
    spectrum = cube.image.read_pixel(row, col)
    return np.asarray(spectrum, dtype=np.float32)


def nearest_band_from_wavelength(cube: HSICube, target_wavelength: float) -> int:
    """
    Returns band index closest to a target wavelength.
    """
    if cube.wavelengths is None:
        raise ValueError("No wavelength metadata found in this cube.")

    return int(np.argmin(np.abs(cube.wavelengths - target_wavelength)))


def choose_default_rgb_bands(cube: HSICube) -> tuple[int, int, int]:
    """
    Chooses default pseudo-RGB bands.

    If visible wavelengths exist, use approximate R/G/B.
    If not, use bands at 70%, 50%, and 30% of the spectral range.
    """
    rows, cols, bands = cube.shape

    if cube.wavelengths is not None:
        wl_min = float(np.nanmin(cube.wavelengths))
        wl_max = float(np.nanmax(cube.wavelengths))

        if wl_min <= 470 and wl_max >= 650:
            red = nearest_band_from_wavelength(cube, 650)
            green = nearest_band_from_wavelength(cube, 550)
            blue = nearest_band_from_wavelength(cube, 470)
            return red, green, blue

    red = int(0.70 * (bands - 1))
    green = int(0.50 * (bands - 1))
    blue = int(0.30 * (bands - 1))

    return red, green, blue


def cube_summary(cube: HSICube) -> dict:
    """
    Returns a clean metadata summary.
    """
    rows, cols, bands = cube.shape

    if cube.wavelengths is not None:
        wavelength_min = float(np.nanmin(cube.wavelengths))
        wavelength_max = float(np.nanmax(cube.wavelengths))
    else:
        wavelength_min = None
        wavelength_max = None

    return {
        "hdr_path": str(cube.hdr_path),
        "rows": rows,
        "cols": cols,
        "bands": bands,
        "interleave": cube.interleave,
        "data_type": cube.dtype,
        "has_wavelengths": cube.wavelengths is not None,
        "wavelength_min": wavelength_min,
        "wavelength_max": wavelength_max,
        "estimated_float32_full_cube_mb": estimate_float32_cube_size_mb(cube),
    }