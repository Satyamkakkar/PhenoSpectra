from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spectraflow.io import HSICube, read_band
from spectraflow.calibration import calibrate_cube_band


EPS = 1e-8


SUPPORTED_STATISTICS = [
    "mean",
    "std",
    "median",
    "p10",
    "p25",
    "p75",
    "p90",
    "min",
    "max",
    "range",
]


COMMON_INDEX_DEFINITIONS = [
    {
        "name": "NDVI",
        "formula": "normalized_difference",
        "a_nm": 670.0,
        "b_nm": 800.0,
        "description": "(NIR - Red) / (NIR + Red)",
    },
    {
        "name": "GNDVI",
        "formula": "normalized_difference",
        "a_nm": 550.0,
        "b_nm": 800.0,
        "description": "(NIR - Green) / (NIR + Green)",
    },
    {
        "name": "NDRE",
        "formula": "normalized_difference",
        "a_nm": 720.0,
        "b_nm": 800.0,
        "description": "(NIR - RedEdge) / (NIR + RedEdge)",
    },
    {
        "name": "PRI",
        "formula": "normalized_difference",
        "a_nm": 570.0,
        "b_nm": 531.0,
        "description": "(R531 - R570) / (R531 + R570)",
    },
    {
        "name": "SR_NIR_RED",
        "formula": "ratio",
        "a_nm": 670.0,
        "b_nm": 800.0,
        "description": "NIR / Red",
    },
]


def _clean_feature_name(text: str) -> str:
    """
    Make safe feature names for CSV columns.
    """
    return (
        str(text)
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )


def wavelength_label(wavelength: float | None, band_index: int) -> str:
    """
    Create wavelength-aware feature suffix.
    """
    if wavelength is None:
        return f"band_{band_index}"

    cleaned = f"{float(wavelength):.2f}".replace(".", "_")
    return f"wl_{cleaned}"


def validate_statistics(statistics: list[str]) -> list[str]:
    """
    Validate selected statistics.
    """
    if statistics is None or len(statistics) == 0:
        return ["mean"]

    cleaned = [s.lower().strip() for s in statistics]

    invalid = [s for s in cleaned if s not in SUPPORTED_STATISTICS]

    if invalid:
        raise ValueError(f"Unsupported statistics: {invalid}")

    return cleaned


def compute_statistics(values: np.ndarray, statistics: list[str]) -> dict[str, float]:
    """
    Compute selected statistics for one band.
    """
    values = np.asarray(values, dtype=np.float32)

    finite = np.isfinite(values)
    values = values[finite]

    if values.size == 0:
        return {stat: np.nan for stat in statistics}

    output = {}

    for stat in statistics:
        if stat == "mean":
            output[stat] = float(np.mean(values))
        elif stat == "std":
            output[stat] = float(np.std(values))
        elif stat == "median":
            output[stat] = float(np.median(values))
        elif stat == "p10":
            output[stat] = float(np.percentile(values, 10))
        elif stat == "p25":
            output[stat] = float(np.percentile(values, 25))
        elif stat == "p75":
            output[stat] = float(np.percentile(values, 75))
        elif stat == "p90":
            output[stat] = float(np.percentile(values, 90))
        elif stat == "min":
            output[stat] = float(np.min(values))
        elif stat == "max":
            output[stat] = float(np.max(values))
        elif stat == "range":
            output[stat] = float(np.max(values) - np.min(values))
        else:
            raise ValueError(f"Unsupported statistic: {stat}")

    return output


def find_nearest_wavelength_band(
    wavelengths: np.ndarray | None,
    target_nm: float,
    max_distance_nm: float = 30.0,
) -> tuple[int | None, float | None, float | None]:
    """
    Find nearest available band for a target wavelength.

    Returns:
        band_index, actual_wavelength, distance_nm
    """
    if wavelengths is None or len(wavelengths) == 0:
        return None, None, None

    wavelengths = np.asarray(wavelengths, dtype=np.float32)

    distances = np.abs(wavelengths - float(target_nm))
    band_index = int(np.argmin(distances))
    distance = float(distances[band_index])
    actual_wavelength = float(wavelengths[band_index])

    if distance > max_distance_nm:
        return None, actual_wavelength, distance

    return band_index, actual_wavelength, distance


def calculate_two_band_index(
    a_value: float,
    b_value: float,
    formula: str,
) -> float:
    """
    Calculate a two-band spectral index.

    A and B are generic reflectance/intensity values.

    normalized_difference:
        (B - A) / (B + A)

    ratio:
        B / A

    difference:
        B - A

    sum:
        B + A

    product:
        B * A
    """
    formula = formula.lower().strip()

    a = float(a_value)
    b = float(b_value)

    if not np.isfinite(a) or not np.isfinite(b):
        return np.nan

    if formula == "normalized_difference":
        denom = b + a
        if abs(denom) < EPS:
            return np.nan
        return float((b - a) / denom)

    if formula == "ratio":
        if abs(a) < EPS:
            return np.nan
        return float(b / a)

    if formula == "difference":
        return float(b - a)

    if formula == "sum":
        return float(b + a)

    if formula == "product":
        return float(b * a)

    raise ValueError(f"Unsupported index formula: {formula}")


def compute_common_indices_from_spectrum(
    spectrum: np.ndarray,
    wavelengths: np.ndarray | None,
    selected_index_names: list[str] | None = None,
    max_distance_nm: float = 30.0,
) -> dict[str, float]:
    """
    Compute selected common vegetation/spectral indices from one mean spectrum.

    If selected_index_names is None, all common indices are computed.
    If a required wavelength is not available, the index value becomes NaN.
    """
    if selected_index_names is None:
        definitions = COMMON_INDEX_DEFINITIONS
    else:
        selected_clean = {name.strip().upper() for name in selected_index_names}
        definitions = [
            definition
            for definition in COMMON_INDEX_DEFINITIONS
            if definition["name"].upper() in selected_clean
        ]

    output = {}

    if wavelengths is None:
        for definition in definitions:
            output[f"vi_{definition['name']}"] = np.nan
        return output

    spectrum = np.asarray(spectrum, dtype=np.float32)

    for definition in definitions:
        name = definition["name"]
        formula = definition["formula"]
        a_nm = definition["a_nm"]
        b_nm = definition["b_nm"]

        a_idx, _, _ = find_nearest_wavelength_band(
            wavelengths=wavelengths,
            target_nm=a_nm,
            max_distance_nm=max_distance_nm,
        )

        b_idx, _, _ = find_nearest_wavelength_band(
            wavelengths=wavelengths,
            target_nm=b_nm,
            max_distance_nm=max_distance_nm,
        )

        if a_idx is None or b_idx is None:
            output[f"vi_{name}"] = np.nan
            continue

        output[f"vi_{name}"] = calculate_two_band_index(
            a_value=spectrum[a_idx],
            b_value=spectrum[b_idx],
            formula=formula,
        )

    return output


def compute_custom_indices_from_spectrum(
    spectrum: np.ndarray,
    wavelengths: np.ndarray | None,
    custom_indices: list[dict] | None,
    max_distance_nm: float = 30.0,
) -> dict[str, float]:
    """
    Compute user-defined two-band indices.

    Each custom index should look like:

    {
        "name": "my_index",
        "formula": "normalized_difference",
        "a_nm": 680,
        "b_nm": 800
    }
    """
    output = {}

    if custom_indices is None or len(custom_indices) == 0:
        return output

    spectrum = np.asarray(spectrum, dtype=np.float32)

    for custom in custom_indices:
        name = _clean_feature_name(custom.get("name", "custom_index"))
        formula = custom.get("formula", "normalized_difference")
        a_nm = float(custom["a_nm"])
        b_nm = float(custom["b_nm"])

        if wavelengths is None:
            output[f"custom_{name}"] = np.nan
            continue

        a_idx, _, _ = find_nearest_wavelength_band(
            wavelengths=wavelengths,
            target_nm=a_nm,
            max_distance_nm=max_distance_nm,
        )

        b_idx, _, _ = find_nearest_wavelength_band(
            wavelengths=wavelengths,
            target_nm=b_nm,
            max_distance_nm=max_distance_nm,
        )

        if a_idx is None or b_idx is None:
            output[f"custom_{name}"] = np.nan
            continue

        output[f"custom_{name}"] = calculate_two_band_index(
            a_value=spectrum[a_idx],
            b_value=spectrum[b_idx],
            formula=formula,
        )

    return output


def extract_engineered_features_for_sample(
    sample_id: str,
    sample_cube: HSICube,
    mask: np.ndarray,
    statistics: list[str] | None = None,
    white_cube: HSICube | None = None,
    dark_cube: HSICube | None = None,
    clip_output: bool = True,
    include_common_indices: bool = True,
    common_index_names: list[str] | None = None,
    custom_indices: list[dict] | None = None,
    max_index_wavelength_distance_nm: float = 30.0,
) -> dict:
    """
    Extract engineered features for one sample.

    Features include:
    - per-band statistics: mean, std, median, p10, p90, etc.
    - common indices from mean spectrum
    - custom two-band indices

    Reads one band at a time for memory safety.
    """
    statistics = validate_statistics(statistics)

    mask = np.asarray(mask).astype(bool)

    if mask.sum() == 0:
        raise ValueError("Mask contains zero pixels. Cannot extract engineered features.")

    rows, cols, bands = sample_cube.shape

    if mask.shape != (rows, cols):
        raise ValueError(
            f"Mask shape {mask.shape} does not match cube shape {(rows, cols)}."
        )

    is_raw_mode = white_cube is not None and dark_cube is not None

    wavelengths = sample_cube.wavelengths

    feature_row = {
        "sample_id": sample_id,
    }

    mean_spectrum = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        if is_raw_mode:
            band = calibrate_cube_band(
                sample_cube=sample_cube,
                white_cube=white_cube,
                dark_cube=dark_cube,
                band_index=band_index,
                clip_output=clip_output,
            )
        else:
            band = read_band(sample_cube, band_index)

        values = band[mask]

        band_stats = compute_statistics(values, statistics)

        if "mean" in band_stats:
            mean_spectrum[band_index] = band_stats["mean"]
        else:
            mean_spectrum[band_index] = float(np.nanmean(values))

        if wavelengths is not None and len(wavelengths) == bands:
            suffix = wavelength_label(float(wavelengths[band_index]), band_index)
        else:
            suffix = wavelength_label(None, band_index)

        for stat_name, stat_value in band_stats.items():
            feature_row[f"{stat_name}_{suffix}"] = stat_value

    if include_common_indices:
        common_indices = compute_common_indices_from_spectrum(
            spectrum=mean_spectrum,
            wavelengths=wavelengths,
            selected_index_names=common_index_names,
            max_distance_nm=max_index_wavelength_distance_nm,
        )
        feature_row.update(common_indices)

    custom_index_values = compute_custom_indices_from_spectrum(
        spectrum=mean_spectrum,
        wavelengths=wavelengths,
        custom_indices=custom_indices,
        max_distance_nm=max_index_wavelength_distance_nm,
    )
    feature_row.update(custom_index_values)

    return feature_row


def save_engineered_features(
    engineered_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save engineered feature table.
    """
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    engineered_df.to_csv(output_path, index=False)
    return output_path