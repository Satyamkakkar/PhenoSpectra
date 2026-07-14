from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def _as_1d_float_array(spectrum: np.ndarray) -> np.ndarray:
    """
    Convert input spectrum to clean 1D float32 array.
    """
    arr = np.asarray(spectrum, dtype=np.float32).reshape(-1)

    if arr.size == 0:
        raise ValueError("Spectrum is empty.")

    return arr


def fill_nan_linear(spectrum: np.ndarray) -> np.ndarray:
    """
    Fill NaN/Inf values using linear interpolation.

    If all values are invalid, returns zeros.
    """
    arr = _as_1d_float_array(spectrum).copy()

    finite = np.isfinite(arr)

    if finite.all():
        return arr

    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)

    x = np.arange(arr.size)
    arr[~finite] = np.interp(x[~finite], x[finite], arr[finite])

    return arr.astype(np.float32)


def snv(spectrum: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Standard Normal Variate preprocessing.

    Formula:
        (spectrum - mean) / std

    Useful for reducing scattering/intensity variation.
    """
    arr = fill_nan_linear(spectrum)

    mean = float(np.mean(arr))
    std = float(np.std(arr))

    if std < eps:
        return np.zeros_like(arr, dtype=np.float32)

    return ((arr - mean) / std).astype(np.float32)


def minmax_normalize(spectrum: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize spectrum to 0-1 range.
    """
    arr = fill_nan_linear(spectrum)

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    denom = max_val - min_val

    if denom < eps:
        return np.zeros_like(arr, dtype=np.float32)

    return ((arr - min_val) / denom).astype(np.float32)


def area_normalize(spectrum: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize spectrum by total absolute area.

    Useful when comparing spectral shape more than magnitude.
    """
    arr = fill_nan_linear(spectrum)

    area = float(np.sum(np.abs(arr)))

    if area < eps:
        return np.zeros_like(arr, dtype=np.float32)

    return (arr / area).astype(np.float32)


def savgol_smooth(
    spectrum: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing.

    window_length must be odd and greater than polyorder.
    """
    arr = fill_nan_linear(spectrum)
    n = arr.size

    if window_length >= n:
        window_length = n - 1 if n % 2 == 0 else n

    if window_length % 2 == 0:
        window_length -= 1

    if window_length <= polyorder:
        window_length = polyorder + 2
        if window_length % 2 == 0:
            window_length += 1

    if window_length > n:
        raise ValueError(
            f"Invalid Savitzky-Golay settings for spectrum length {n}."
        )

    return savgol_filter(
        arr,
        window_length=window_length,
        polyorder=polyorder,
        deriv=0,
    ).astype(np.float32)


def savgol_derivative(
    spectrum: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    derivative_order: int = 1,
) -> np.ndarray:
    """
    Apply Savitzky-Golay derivative.

    derivative_order:
        1 = first derivative
        2 = second derivative
    """
    arr = fill_nan_linear(spectrum)
    n = arr.size

    if derivative_order not in [1, 2]:
        raise ValueError("derivative_order must be 1 or 2.")

    if window_length >= n:
        window_length = n - 1 if n % 2 == 0 else n

    if window_length % 2 == 0:
        window_length -= 1

    if window_length <= polyorder:
        window_length = polyorder + 2
        if window_length % 2 == 0:
            window_length += 1

    if window_length > n:
        raise ValueError(
            f"Invalid Savitzky-Golay settings for spectrum length {n}."
        )

    return savgol_filter(
        arr,
        window_length=window_length,
        polyorder=polyorder,
        deriv=derivative_order,
    ).astype(np.float32)


def msc(
    spectrum: np.ndarray,
    reference_spectrum: np.ndarray | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Multiplicative Scatter Correction for one spectrum.

    For a single spectrum, if no reference is provided, this function uses
    the spectrum mean-centered trend as a simple reference.

    In batch mode later, reference_spectrum should usually be the mean
    spectrum of the training set.
    """
    arr = fill_nan_linear(spectrum)

    if reference_spectrum is None:
        reference = arr.copy()
    else:
        reference = fill_nan_linear(reference_spectrum)

    if reference.shape != arr.shape:
        raise ValueError("reference_spectrum must have same shape as spectrum.")

    A = np.vstack([reference, np.ones_like(reference)]).T

    slope, intercept = np.linalg.lstsq(A, arr, rcond=None)[0]

    if abs(slope) < eps:
        return arr.astype(np.float32)

    corrected = (arr - intercept) / slope

    return corrected.astype(np.float32)


def apply_preprocessing(
    spectrum: np.ndarray,
    method: str,
    window_length: int = 11,
    polyorder: int = 2,
    reference_spectrum: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply one preprocessing method by name.
    """
    method_clean = method.lower().strip()

    if method_clean in ["raw", "none"]:
        return fill_nan_linear(spectrum)

    if method_clean == "snv":
        return snv(spectrum)

    if method_clean == "msc":
        return msc(spectrum, reference_spectrum=reference_spectrum)

    if method_clean in ["minmax", "min-max"]:
        return minmax_normalize(spectrum)

    if method_clean in ["area", "area_normalize", "area normalization"]:
        return area_normalize(spectrum)

    if method_clean in ["savgol", "savitzky-golay", "savgol_smooth"]:
        return savgol_smooth(
            spectrum,
            window_length=window_length,
            polyorder=polyorder,
        )

    if method_clean in ["first_derivative", "1st_derivative", "derivative1"]:
        return savgol_derivative(
            spectrum,
            window_length=window_length,
            polyorder=polyorder,
            derivative_order=1,
        )

    if method_clean in ["second_derivative", "2nd_derivative", "derivative2"]:
        return savgol_derivative(
            spectrum,
            window_length=window_length,
            polyorder=polyorder,
            derivative_order=2,
        )

    raise ValueError(f"Unknown preprocessing method: {method}")


def preprocess_spectrum_dataframe(
    df: pd.DataFrame,
    intensity_column: str = "mean_intensity",
    methods: list[str] | None = None,
    window_length: int = 11,
    polyorder: int = 2,
) -> pd.DataFrame:
    """
    Apply multiple preprocessing methods to a spectrum dataframe.

    Returns a dataframe containing original band/wavelength columns
    plus one column per preprocessing method.
    """
    if intensity_column not in df.columns:
        raise ValueError(f"Column not found: {intensity_column}")

    if methods is None:
        methods = [
            "raw",
            "savgol",
            "snv",
            "msc",
            "first_derivative",
            "second_derivative",
            "minmax",
        ]

    output = pd.DataFrame()

    if "band_index" in df.columns:
        output["band_index"] = df["band_index"].values

    if "wavelength_nm" in df.columns:
        output["wavelength_nm"] = df["wavelength_nm"].values

    spectrum = df[intensity_column].values.astype(np.float32)

    for method in methods:
        output[method] = apply_preprocessing(
            spectrum=spectrum,
            method=method,
            window_length=window_length,
            polyorder=polyorder,
        )

    return output