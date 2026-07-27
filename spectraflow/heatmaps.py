from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectraflow.io import read_band
from spectraflow.calibration import calibrate_cube_band


EPS = 1e-8


INDEX_MAP_DEFINITIONS = [
    {
        "name": "NDVI",
        "formula": "normalized_difference",
        "a_nm": 670.0,
        "b_nm": 800.0,
        "description": "(NIR - Red) / (NIR + Red). Often useful for vegetation/chlorophyll contrast.",
    },
    {
        "name": "GNDVI",
        "formula": "normalized_difference",
        "a_nm": 550.0,
        "b_nm": 800.0,
        "description": "(NIR - Green) / (NIR + Green). Often related to green pigment/chlorophyll contrast.",
    },
    {
        "name": "NDRE",
        "formula": "normalized_difference",
        "a_nm": 720.0,
        "b_nm": 800.0,
        "description": "(NIR - Red-edge) / (NIR + Red-edge). Often useful around red-edge behavior.",
    },
    {
        "name": "PRI",
        "formula": "normalized_difference",
        "a_nm": 570.0,
        "b_nm": 531.0,
        "description": "(R531 - R570) / (R531 + R570). Pigment/stress-related index.",
    },
    {
        "name": "SR_NIR_RED",
        "formula": "ratio",
        "a_nm": 670.0,
        "b_nm": 800.0,
        "description": "NIR / Red simple ratio.",
    },
    {
        "name": "NDWI_860_1240",
        "formula": "normalized_difference",
        "a_nm": 1240.0,
        "b_nm": 860.0,
        "description": "(R860 - R1240) / (R860 + R1240). Water-related; requires SWIR coverage.",
    },
    {
        "name": "MSI_1600_820",
        "formula": "ratio",
        "a_nm": 820.0,
        "b_nm": 1600.0,
        "description": "R1600 / R820 moisture stress index; requires SWIR coverage.",
    },
    {
        "name": "R970_R900",
        "formula": "ratio",
        "a_nm": 900.0,
        "b_nm": 970.0,
        "description": "R970 / R900 water absorption contrast; requires bands near 970 nm.",
    },
]


def nearest_band_for_wavelength(
    wavelengths: np.ndarray,
    target_nm: float,
    max_distance_nm: float = 30.0,
) -> tuple[int, float, float]:
    if wavelengths is None:
        raise ValueError("Cube does not contain wavelength metadata.")

    wavelengths = np.asarray(wavelengths, dtype=float)

    distances = np.abs(wavelengths - float(target_nm))
    band_index = int(np.nanargmin(distances))
    actual_nm = float(wavelengths[band_index])
    distance_nm = float(distances[band_index])

    if distance_nm > max_distance_nm:
        raise ValueError(
            f"No band close enough to {target_nm:.2f} nm. "
            f"Nearest is {actual_nm:.2f} nm, distance {distance_nm:.2f} nm."
        )

    return band_index, actual_nm, distance_nm


def compute_index_formula(
    a_band: np.ndarray,
    b_band: np.ndarray,
    formula: str,
) -> np.ndarray:
    a = a_band.astype(np.float32)
    b = b_band.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        if formula == "normalized_difference":
            result = (b - a) / (b + a + EPS)
        elif formula == "ratio":
            result = b / (a + EPS)
        elif formula == "difference":
            result = b - a
        elif formula == "sum":
            result = b + a
        elif formula == "product":
            result = b * a
        else:
            raise ValueError(f"Unsupported index formula: {formula}")

    result = result.astype(np.float32)
    result[~np.isfinite(result)] = np.nan

    return result


def read_reflectance_band(
    cube,
    band_index: int,
    white_cube=None,
    dark_cube=None,
    clip_output: bool = True,
) -> np.ndarray:
    if white_cube is not None and dark_cube is not None:
        return calibrate_cube_band(
            sample_cube=cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=int(band_index),
            clip_output=clip_output,
        ).astype(np.float32)

    return read_band(cube, int(band_index)).astype(np.float32)


def make_index_map(
    cube,
    index_definition: dict,
    white_cube=None,
    dark_cube=None,
    mask: np.ndarray | None = None,
    clip_output: bool = True,
    max_distance_nm: float = 30.0,
) -> dict:
    wavelengths = cube.wavelengths

    a_idx, a_actual, a_distance = nearest_band_for_wavelength(
        wavelengths=wavelengths,
        target_nm=float(index_definition["a_nm"]),
        max_distance_nm=max_distance_nm,
    )

    b_idx, b_actual, b_distance = nearest_band_for_wavelength(
        wavelengths=wavelengths,
        target_nm=float(index_definition["b_nm"]),
        max_distance_nm=max_distance_nm,
    )

    a_band = read_reflectance_band(
        cube=cube,
        band_index=a_idx,
        white_cube=white_cube,
        dark_cube=dark_cube,
        clip_output=clip_output,
    )

    b_band = read_reflectance_band(
        cube=cube,
        band_index=b_idx,
        white_cube=white_cube,
        dark_cube=dark_cube,
        clip_output=clip_output,
    )

    heatmap = compute_index_formula(
        a_band=a_band,
        b_band=b_band,
        formula=index_definition["formula"],
    )

    if mask is not None:
        if mask.shape != heatmap.shape:
            raise ValueError(
                f"Mask shape {mask.shape} does not match heatmap shape {heatmap.shape}."
            )

        heatmap = heatmap.copy()
        heatmap[~mask.astype(bool)] = np.nan

    return {
        "index_name": index_definition["name"],
        "heatmap": heatmap,
        "a_band_index": a_idx,
        "b_band_index": b_idx,
        "a_target_nm": float(index_definition["a_nm"]),
        "b_target_nm": float(index_definition["b_nm"]),
        "a_actual_nm": a_actual,
        "b_actual_nm": b_actual,
        "a_distance_nm": a_distance,
        "b_distance_nm": b_distance,
        "formula": index_definition["formula"],
        "description": index_definition.get("description", ""),
    }


def percentile_limits(
    image: np.ndarray,
    lower_percentile: float = 2,
    upper_percentile: float = 98,
) -> tuple[float, float]:
    finite = image[np.isfinite(image)]

    if finite.size == 0:
        return 0.0, 1.0

    vmin = float(np.percentile(finite, lower_percentile))
    vmax = float(np.percentile(finite, upper_percentile))

    if np.isclose(vmin, vmax):
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))

    if np.isclose(vmin, vmax):
        vmin = vmin - 1.0
        vmax = vmax + 1.0

    return vmin, vmax


def save_heatmap_png(
    heatmap: np.ndarray,
    output_path: str | Path,
    title: str | None = None,
    cmap: str = "viridis",
) -> Path:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vmin, vmax = percentile_limits(heatmap)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        heatmap,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    if title is not None:
        ax.set_title(title)

    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def save_heatmap_csv(
    heatmap: np.ndarray,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(heatmap).to_csv(output_path, index=False)

    return output_path


def check_index_availability(
    wavelengths: np.ndarray,
    max_distance_nm: float = 30.0,
) -> pd.DataFrame:
    rows = []

    for definition in INDEX_MAP_DEFINITIONS:
        try:
            a_idx, a_actual, a_distance = nearest_band_for_wavelength(
                wavelengths=wavelengths,
                target_nm=float(definition["a_nm"]),
                max_distance_nm=max_distance_nm,
            )

            b_idx, b_actual, b_distance = nearest_band_for_wavelength(
                wavelengths=wavelengths,
                target_nm=float(definition["b_nm"]),
                max_distance_nm=max_distance_nm,
            )

            available = True
            note = "available"

        except Exception as error:
            a_idx = None
            b_idx = None
            a_actual = None
            b_actual = None
            a_distance = None
            b_distance = None
            available = False
            note = str(error)

        rows.append(
            {
                "index_name": definition["name"],
                "available": available,
                "a_target_nm": definition["a_nm"],
                "b_target_nm": definition["b_nm"],
                "a_actual_nm": a_actual,
                "b_actual_nm": b_actual,
                "a_band_index": a_idx,
                "b_band_index": b_idx,
                "a_distance_nm": a_distance,
                "b_distance_nm": b_distance,
                "formula": definition["formula"],
                "description": definition["description"],
                "note": note,
            }
        )

    return pd.DataFrame(rows)