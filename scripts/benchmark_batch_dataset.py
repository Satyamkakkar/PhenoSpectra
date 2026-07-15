from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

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
from spectraflow.utils import get_memory_mb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch dataset builder for SpectraFlow AI."
    )

    parser.add_argument(
        "--root",
        required=True,
        help="Root folder containing hyperspectral sample folders.",
    )

    parser.add_argument(
        "--mode",
        choices=["calibrated", "raw"],
        default="calibrated",
        help="Use 'raw' if white/dark references are needed.",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=10,
        help="Maximum number of samples to process.",
    )

    parser.add_argument(
        "--band",
        type=int,
        default=None,
        help="Band index for segmentation. Default is middle band.",
    )

    parser.add_argument(
        "--method",
        choices=["otsu", "manual"],
        default="otsu",
        help="Segmentation method.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Manual threshold value if method is manual.",
    )

    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert mask threshold direction.",
    )

    parser.add_argument(
        "--left-border",
        type=int,
        default=80,
        help="Number of left border columns to exclude.",
    )

    parser.add_argument(
        "--right-border",
        type=int,
        default=140,
        help="Number of right border columns to exclude.",
    )

    parser.add_argument(
        "--min-size",
        type=int,
        default=500,
        help="Minimum object size for cleaning.",
    )

    parser.add_argument(
        "--no-fill-holes",
        action="store_true",
        help="Disable hole filling.",
    )

    parser.add_argument(
        "--no-keep-largest",
        action="store_true",
        help="Disable largest-component selection.",
    )

    parser.add_argument(
        "--preprocess",
        default="raw",
        choices=[
            "raw",
            "savgol",
            "snv",
            "msc",
            "first_derivative",
            "second_derivative",
            "minmax",
            "area",
        ],
        help="Preprocessing method for master feature table.",
    )

    parser.add_argument(
        "--window-length",
        type=int,
        default=11,
        help="Savitzky-Golay window length.",
    )

    parser.add_argument(
        "--polyorder",
        type=int,
        default=2,
        help="Savitzky-Golay polynomial order.",
    )

    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Do not clip calibrated reflectance to 0-1.",
    )

    return parser.parse_args()


def is_reference_hdr(path: Path) -> bool:
    """
    Returns True if HDR looks like white/dark reference.
    """
    name = path.name.lower()
    return (
        "whiteref" in name
        or "white" in name
        or "darkref" in name
        or "dark" in name
    )


def find_sample_hdrs(root: Path) -> list[Path]:
    """
    Finds sample HDR files while excluding white/dark references.
    """
    all_hdrs = sorted(root.rglob("*.hdr"))
    sample_hdrs = [p for p in all_hdrs if not is_reference_hdr(p)]
    return sample_hdrs


def find_reference_hdr(sample_hdr: Path, ref_type: str) -> Path | None:
    """
    Finds white or dark reference HDR near the sample HDR.

    Looks first in the same folder, then one folder above.
    """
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
    """
    return path.stem


def process_one_sample(
    sample_hdr: Path,
    output_dir: Path,
    args,
) -> dict:
    """
    Process one HSI sample:
    open → optional calibration → segmentation → spectrum extraction.
    """
    sample_id = sample_id_from_path(sample_hdr)
    sample_output_dir = output_dir / "per_sample" / sample_id
    sample_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing sample: {sample_id}")
    print(f"  HDR: {sample_hdr}")

    sample_cube = open_hsi(sample_hdr)

    white_cube = None
    dark_cube = None

    is_raw_mode = args.mode == "raw"
    clip_output = not args.no_clip

    if is_raw_mode:
        white_hdr = find_reference_hdr(sample_hdr, "white")
        dark_hdr = find_reference_hdr(sample_hdr, "dark")

        if white_hdr is None or dark_hdr is None:
            raise FileNotFoundError(
                f"Could not find white/dark reference for sample: {sample_hdr}"
            )

        print(f"  White ref: {white_hdr}")
        print(f"  Dark ref:  {dark_hdr}")

        white_cube = open_hsi(white_hdr)
        dark_cube = open_hsi(dark_hdr)
        check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    rows, cols, bands = sample_cube.shape
    selected_band = args.band if args.band is not None else bands // 2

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

    if args.method == "otsu":
        raw_mask, threshold_used = segment_otsu(
            analysis_band_display,
            invert=args.invert,
        )
    else:
        raw_mask = segment_manual_threshold(
            analysis_band_display,
            threshold=args.threshold,
            invert=args.invert,
        )
        threshold_used = args.threshold

    mask = exclude_border_columns(
        raw_mask,
        left_cols=args.left_border,
        right_cols=args.right_border,
    )

    mask = clean_mask(
        mask,
        remove_small=True,
        min_size=args.min_size,
        fill_holes=not args.no_fill_holes,
    )

    if not args.no_keep_largest:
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
        method=args.preprocess,
        window_length=args.window_length,
        polyorder=args.polyorder,
    )

    result = {
        "sample_id": sample_id,
        "sample_hdr": str(sample_hdr),
        "rows": rows,
        "cols": cols,
        "bands": bands,
        "segmentation_band": selected_band,
        "segmentation_method": args.method,
        "threshold_used": threshold_used,
        "masked_pixels": mask_stats["masked_pixels"],
        "mask_percentage": mask_stats["mask_percentage"],
        "spectrum_csv": str(spectrum_csv),
        "mean_spectrum": mean_spectrum,
        "preprocessed_spectrum": preprocessed_spectrum,
        "wavelengths": sample_cube.wavelengths,
    }

    return result


def build_master_table(results: list[dict], use_preprocessed: bool = True) -> pd.DataFrame:
    """
    Builds one master feature table:
        sample_id | band_0 | band_1 | ...
    """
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
    """
    Builds summary table for quality control.
    """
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


def main():
    args = parse_args()

    root = Path(args.root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "data" / "outputs" / f"batch_dataset_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n======================================")
    print("SpectraFlow AI — Phase 4 Batch Dataset Builder")
    print("======================================\n")

    print(f"Root folder: {root}")
    print(f"Mode: {args.mode}")
    print(f"Max samples: {args.max_samples}")
    print(f"Preprocessing method: {args.preprocess}")
    print(f"Initial memory: {get_memory_mb():.2f} MB")

    sample_hdrs = find_sample_hdrs(root)

    if len(sample_hdrs) == 0:
        raise FileNotFoundError(f"No sample .hdr files found under: {root}")

    sample_hdrs = sample_hdrs[: args.max_samples]

    print(f"\nFound {len(sample_hdrs)} sample HDR files to process.")

    results = []
    failed = []

    for sample_hdr in sample_hdrs:
        try:
            result = process_one_sample(
                sample_hdr=sample_hdr,
                output_dir=output_dir,
                args=args,
            )
            results.append(result)

        except Exception as error:
            print(f"\nFAILED: {sample_hdr}")
            print(f"  Error: {error}")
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

    master_csv = output_dir / f"master_features_{args.preprocess}.csv"
    summary_csv = output_dir / "batch_summary.csv"

    master_df.to_csv(master_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    if len(failed) > 0:
        failed_df = pd.DataFrame(failed)
        failed_csv = output_dir / "failed_samples.csv"
        failed_df.to_csv(failed_csv, index=False)
    else:
        failed_csv = None

    print("\n======================================")
    print("Batch dataset builder completed.")
    print(f"Successful samples: {len(results)}")
    print(f"Failed samples: {len(failed)}")
    print(f"Master feature table: {master_csv}")
    print(f"Batch summary: {summary_csv}")

    if failed_csv is not None:
        print(f"Failed samples table: {failed_csv}")

    print(f"Final memory: {get_memory_mb():.2f} MB")
    print(f"Outputs saved in: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()