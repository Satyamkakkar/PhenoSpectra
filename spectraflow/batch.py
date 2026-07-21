from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectraflow.io import open_hsi, read_band
from spectraflow.visualization import normalize_for_display
from spectraflow.calibration import (
    check_calibration_compatibility,
    calibrate_cube_band,
)
from spectraflow.segmentation import (
    segment_manual_threshold,
    segment_otsu,
    exclude_border_columns,
    clean_mask,
    keep_largest_component,
    make_mask_overlay,
    mask_summary,
)
from spectraflow.features import (
    extract_masked_mean_spectrum,
    extract_calibrated_masked_mean_spectrum,
    spectrum_to_dataframe,
)
from spectraflow.preprocessing import apply_preprocessing

from spectraflow.feature_engineering import extract_engineered_features_for_sample

def is_reference_hdr(path: Path) -> bool:
    name = path.name.lower()
    return (
        "whiteref" in name
        or "white" in name
        or "darkref" in name
        or "dark" in name
    )


def find_sample_hdrs(root: str | Path) -> list[Path]:
    root = Path(root).expanduser().resolve()
    all_hdrs = sorted(root.rglob("*.hdr"))
    return [p for p in all_hdrs if not is_reference_hdr(p)]


def find_reference_hdr(sample_hdr: Path, ref_type: str) -> Path | None:
    ref_type = ref_type.lower()

    search_dirs = [
        sample_hdr.parent,
        sample_hdr.parent.parent,
    ]

    if ref_type == "white":
        keywords = ["whiteref", "white"]
    elif ref_type == "dark":
        keywords = ["darkref", "dark"]
    else:
        raise ValueError("ref_type must be 'white' or 'dark'.")

    candidates = []

    for folder in search_dirs:
        if not folder.exists():
            continue

        for hdr in folder.glob("*.hdr"):
            name = hdr.name.lower()
            if any(keyword in name for keyword in keywords):
                candidates.append(hdr)

    if len(candidates) == 0:
        return None

    return sorted(candidates)[0]


def sample_id_from_path(path: Path) -> str:
    """
    Creates a clean sample ID from HDR path.

    Normal case:
        sundm_1.hdr -> sundm_1

    Living Optics case:
        118_M_1_01_VIEW1.ENVI/frame.hdr -> 118_M_1_01_VIEW1
    """
    path = Path(path)

    generic_file_names = {
        "frame",
        "capture",
        "raw",
        "image",
        "data",
    }

    stem = path.stem.strip()

    if stem.lower() in generic_file_names:
        parent_name = path.parent.name.strip()

        if parent_name.lower().endswith(".envi"):
            parent_name = parent_name[:-5]

        return parent_name

    return stem


def process_one_sample_batch(
    sample_hdr: Path,
    output_dir: Path,
    mode: str,
    segmentation_band: int | None,
    segmentation_method: str,
    manual_threshold: float,
    invert: bool,
    left_border: int,
    right_border: int,
    min_size: int,
    fill_holes: bool,
    keep_largest: bool,
    preprocess: str,
    window_length: int,
    polyorder: int,
    clip_output: bool,
    feature_statistics: list[str] | None = None,
    include_common_indices: bool = True,
    common_index_names: list[str] | None = None,
    custom_indices: list[dict] | None = None,
) -> dict:
    sample_id = sample_id_from_path(sample_hdr)
    sample_output_dir = output_dir / "per_sample" / sample_id
    sample_output_dir.mkdir(parents=True, exist_ok=True)

    sample_cube = open_hsi(sample_hdr)

    is_raw_mode = mode == "raw"
    white_cube = None
    dark_cube = None

    if is_raw_mode:
        white_hdr = find_reference_hdr(sample_hdr, "white")
        dark_hdr = find_reference_hdr(sample_hdr, "dark")

        if white_hdr is None or dark_hdr is None:
            raise FileNotFoundError(
                f"Could not find white/dark reference for sample: {sample_hdr}"
            )

        white_cube = open_hsi(white_hdr)
        dark_cube = open_hsi(dark_hdr)
        check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    rows, cols, bands = sample_cube.shape
    selected_band = segmentation_band if segmentation_band is not None else bands // 2

    raw_band = read_band(sample_cube, selected_band)
    raw_band_display = normalize_for_display(raw_band)

    if is_raw_mode:
        analysis_band = calibrate_cube_band(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=selected_band,
            clip_output=clip_output,
        )
    else:
        analysis_band = raw_band

    analysis_band_display = normalize_for_display(analysis_band)

    if segmentation_method == "otsu":
        raw_mask, threshold_used = segment_otsu(
            analysis_band_display,
            invert=invert,
        )
    else:
        raw_mask = segment_manual_threshold(
            analysis_band_display,
            threshold=manual_threshold,
            invert=invert,
        )
        threshold_used = manual_threshold

    mask = exclude_border_columns(
        raw_mask,
        left_cols=left_border,
        right_cols=right_border,
    )

    mask = clean_mask(
        mask,
        remove_small=True,
        min_size=min_size,
        fill_holes=fill_holes,
    )

    if keep_largest:
        mask = keep_largest_component(mask)

    overlay = make_mask_overlay(analysis_band_display, mask)
    mask_stats = mask_summary(mask)

    plt.imsave(sample_output_dir / "segmentation_band.png", analysis_band_display, cmap="gray")
    plt.imsave(sample_output_dir / "mask.png", mask.astype(float), cmap="gray")
    plt.imsave(sample_output_dir / "overlay.png", overlay)

    if is_raw_mode:
        mean_spectrum = extract_calibrated_masked_mean_spectrum(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            mask=mask,
            clip_output=clip_output,
        )
    else:
        mean_spectrum = extract_masked_mean_spectrum(
            cube=sample_cube,
            mask=mask,
        )

    spectrum_df = spectrum_to_dataframe(sample_cube, mean_spectrum)
    spectrum_csv = sample_output_dir / "mean_spectrum.csv"
    spectrum_df.to_csv(spectrum_csv, index=False)

    preprocessed_spectrum = apply_preprocessing(
        spectrum=mean_spectrum,
        method=preprocess,
        window_length=window_length,
        polyorder=polyorder,
    )

    engineered_features = extract_engineered_features_for_sample(
        sample_id=sample_id,
        sample_cube=sample_cube,
        mask=mask,
        statistics=feature_statistics if feature_statistics is not None else ["mean"],
        white_cube=white_cube,
        dark_cube=dark_cube,
        clip_output=clip_output,
        include_common_indices=include_common_indices,
        common_index_names=common_index_names,
        custom_indices=custom_indices,
    )

    return {
        "sample_id": sample_id,
        "sample_hdr": str(sample_hdr),
        "rows": rows,
        "cols": cols,
        "bands": bands,
        "segmentation_band": selected_band,
        "segmentation_method": segmentation_method,
        "threshold_used": threshold_used,
        "masked_pixels": mask_stats["masked_pixels"],
        "mask_percentage": mask_stats["mask_percentage"],
        "spectrum_csv": str(spectrum_csv),
        "mean_spectrum": mean_spectrum,
        "preprocessed_spectrum": preprocessed_spectrum,
        "engineered_features": engineered_features,
        "wavelengths": sample_cube.wavelengths,
    }


def build_master_table(results: list[dict], use_preprocessed: bool = True) -> pd.DataFrame:
    rows = []

    for result in results:
        spectrum = (
            result["preprocessed_spectrum"]
            if use_preprocessed
            else result["mean_spectrum"]
        )

        row = {
            "sample_id": result["sample_id"],
            "sample_hdr": result["sample_hdr"],
        }

        wavelengths = result["wavelengths"]

        for idx, value in enumerate(spectrum):
            if wavelengths is not None and len(wavelengths) == len(spectrum):
                col_name = f"wl_{float(wavelengths[idx]):.2f}"
            else:
                col_name = f"band_{idx}"

            row[col_name] = float(value)

        rows.append(row)

    return pd.DataFrame(rows)


def build_summary_table(results: list[dict]) -> pd.DataFrame:
    summary_rows = []

    for result in results:
        summary_rows.append(
            {
                "sample_id": result["sample_id"],
                "sample_hdr": result["sample_hdr"],
                "rows": result["rows"],
                "cols": result["cols"],
                "bands": result["bands"],
                "segmentation_band": result["segmentation_band"],
                "segmentation_method": result["segmentation_method"],
                "threshold_used": result["threshold_used"],
                "masked_pixels": result["masked_pixels"],
                "mask_percentage": result["mask_percentage"],
                "spectrum_csv": result["spectrum_csv"],
            }
        )

    return pd.DataFrame(summary_rows)


def run_batch_dataset_builder(
    root: str | Path,
    output_dir: str | Path | None = None,
    mode: str = "calibrated",
    max_samples: int = 10,
    segmentation_band: int | None = None,
    segmentation_method: str = "otsu",
    manual_threshold: float = 0.5,
    invert: bool = False,
    left_border: int = 80,
    right_border: int = 140,
    min_size: int = 500,
    fill_holes: bool = True,
    keep_largest: bool = True,
    preprocess: str = "raw",
    window_length: int = 11,
    polyorder: int = 2,
    clip_output: bool = True,
    feature_statistics: list[str] | None = None,
    include_common_indices: bool = True,
    common_index_names: list[str] | None = None,
    custom_indices: list[dict] | None = None,
) -> dict:
    root = Path(root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("data") / "outputs" / f"batch_dataset_{timestamp}"
    else:
        output_dir = Path(output_dir).expanduser().resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    sample_hdrs = find_sample_hdrs(root)

    if len(sample_hdrs) == 0:
        raise FileNotFoundError(f"No sample .hdr files found under: {root}")

    sample_hdrs = sample_hdrs[:max_samples]

    results = []
    failed = []

    for sample_hdr in sample_hdrs:
        try:
            result = process_one_sample_batch(
                sample_hdr=sample_hdr,
                output_dir=output_dir,
                mode=mode,
                segmentation_band=segmentation_band,
                segmentation_method=segmentation_method,
                manual_threshold=manual_threshold,
                invert=invert,
                left_border=left_border,
                right_border=right_border,
                min_size=min_size,
                fill_holes=fill_holes,
                keep_largest=keep_largest,
                preprocess=preprocess,
                window_length=window_length,
                polyorder=polyorder,
                clip_output=clip_output,
                feature_statistics=feature_statistics,
                include_common_indices=include_common_indices,
                common_index_names=common_index_names,
                custom_indices=custom_indices,
            )
            results.append(result)

        except Exception as error:
            failed.append(
                {
                    "sample_hdr": str(sample_hdr),
                    "error": str(error),
                }
            )

    if len(results) == 0:
        raise RuntimeError("No samples processed successfully.")

    master_df = build_master_table(results, use_preprocessed=True)
    summary_df = build_summary_table(results)

    engineered_df = pd.DataFrame(
        [result["engineered_features"] for result in results]
    )

    master_csv = output_dir / f"master_features_{preprocess}.csv"
    summary_csv = output_dir / "batch_summary.csv"

    engineered_csv = output_dir / "engineered_features.csv"

    master_df.to_csv(master_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    engineered_df.to_csv(engineered_csv, index=False)

    failed_csv = None

    if len(failed) > 0:
        failed_df = pd.DataFrame(failed)
        failed_csv = output_dir / "failed_samples.csv"
        failed_df.to_csv(failed_csv, index=False)

    return {
        "output_dir": output_dir,
        "successful_count": len(results),
        "failed_count": len(failed),
        "master_csv": master_csv,
        "summary_csv": summary_csv,
        "failed_csv": failed_csv,
        "master_df": master_df,
        "summary_df": summary_df,
        "engineered_csv": engineered_csv,
        "engineered_df": engineered_df,
    }