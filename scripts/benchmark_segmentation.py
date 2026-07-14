from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt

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
    clean_mask,
    keep_largest_component,
    exclude_border_columns,
    make_mask_overlay,
    mask_summary,
)
from spectraflow.features import (
    extract_masked_mean_spectrum,
    extract_masked_std_spectrum,
    extract_calibrated_masked_mean_spectrum,
    extract_calibrated_masked_std_spectrum,
    spectrum_to_dataframe,
)
from spectraflow.utils import get_memory_mb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark segmentation and masked spectrum extraction."
    )

    parser.add_argument(
        "--sample",
        required=True,
        help="Path to sample/main ENVI .hdr file.",
    )

    parser.add_argument(
        "--white",
        default=None,
        help="Path to white reference .hdr file. Required for raw calibration mode.",
    )

    parser.add_argument(
        "--dark",
        default=None,
        help="Path to dark reference .hdr file. Required for raw calibration mode.",
    )

    parser.add_argument(
        "--band",
        type=int,
        default=None,
        help="Band index for segmentation. If not provided, middle band is used.",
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
        help="Manual threshold value. Used only when --method manual.",
    )

    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert threshold direction.",
    )

    parser.add_argument(
        "--min-size",
        type=int,
        default=500,
        help="Minimum object size for small object removal.",
    )

    parser.add_argument(
        "--no-fill-holes",
        action="store_true",
        help="Disable hole filling.",
    )

    parser.add_argument(
        "--no-keep-largest",
        action="store_true",
        help="Do not keep only the largest component.",
    )

    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Do not clip calibrated reflectance to 0-1.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "data" / "outputs" / f"segmentation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    is_raw_mode = args.white is not None or args.dark is not None
    clip_output = not args.no_clip

    if is_raw_mode and (args.white is None or args.dark is None):
        raise ValueError(
            "For raw calibration mode, provide both --white and --dark paths."
        )

    print("\n======================================")
    print("SpectraFlow AI — Phase 2 Segmentation Benchmark")
    print("======================================\n")

    print(f"Sample HDR: {args.sample}")
    print(f"Mode: {'Raw + calibration' if is_raw_mode else 'Already calibrated'}")
    print(f"Initial memory: {get_memory_mb():.2f} MB\n")

    print("[1] Opening sample cube...")
    sample_cube = open_hsi(args.sample)

    white_cube = None
    dark_cube = None

    if is_raw_mode:
        print("[2] Opening white/dark references...")
        white_cube = open_hsi(args.white)
        dark_cube = open_hsi(args.dark)
        check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    rows, cols, bands = sample_cube.shape
    selected_band = args.band if args.band is not None else bands // 2

    print(f"\nCube shape: {sample_cube.shape}")
    print(f"Segmentation band: {selected_band}")
    print(f"Method: {args.method}")
    print(f"Invert: {args.invert}")
    print(f"Memory after opening metadata: {get_memory_mb():.2f} MB")

    print("\n[3] Preparing band for segmentation...")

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
        analysis_label = "calibrated"
    else:
        analysis_band = raw_band
        analysis_label = "already_calibrated_or_raw_input"

    analysis_band_display = normalize_for_display(analysis_band)

    print("\n[4] Creating mask...")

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
        left_cols=80,
        right_cols=140,
    )

    mask = clean_mask(
        mask,
        remove_small=True,
        min_size=args.min_size,
        fill_holes=not args.no_fill_holes,
    )

    if not args.no_keep_largest:
        mask = keep_largest_component(mask)

    summary = mask_summary(mask)

    print(f"Threshold used: {threshold_used:.4f}")
    print("Mask summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    overlay = make_mask_overlay(analysis_band_display, mask)

    raw_band_path = output_dir / f"raw_band_{selected_band}.png"
    analysis_band_path = output_dir / f"{analysis_label}_band_{selected_band}.png"
    raw_mask_path = output_dir / "raw_mask.png"
    clean_mask_path = output_dir / "clean_mask.png"
    overlay_path = output_dir / "mask_overlay.png"

    plt.imsave(raw_band_path, raw_band_display, cmap="gray")
    plt.imsave(analysis_band_path, analysis_band_display, cmap="gray")
    plt.imsave(raw_mask_path, raw_mask.astype(float), cmap="gray")
    plt.imsave(clean_mask_path, mask.astype(float), cmap="gray")
    plt.imsave(overlay_path, overlay)

    print(f"\nSaved raw band: {raw_band_path}")
    print(f"Saved segmentation band: {analysis_band_path}")
    print(f"Saved raw mask: {raw_mask_path}")
    print(f"Saved clean mask: {clean_mask_path}")
    print(f"Saved overlay: {overlay_path}")

    print("\n[5] Extracting masked mean and std spectrum...")

    if is_raw_mode:
        mean_spectrum = extract_calibrated_masked_mean_spectrum(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            mask=mask,
            clip_output=clip_output,
        )
        std_spectrum = extract_calibrated_masked_std_spectrum(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            mask=mask,
            clip_output=clip_output,
        )
    else:
        mean_spectrum = extract_masked_mean_spectrum(sample_cube, mask)
        std_spectrum = extract_masked_std_spectrum(sample_cube, mask)

    spectrum_df = spectrum_to_dataframe(sample_cube, mean_spectrum, std_spectrum)

    spectrum_csv_path = output_dir / "masked_mean_std_spectrum.csv"
    spectrum_df.to_csv(spectrum_csv_path, index=False)

    if "wavelength_nm" in spectrum_df.columns:
        x_col = "wavelength_nm"
        x_label = "Wavelength (nm)"
    else:
        x_col = "band_index"
        x_label = "Band index"

    spectrum_plot_path = output_dir / "masked_mean_spectrum.png"

    plt.figure(figsize=(10, 4))
    plt.plot(spectrum_df[x_col], spectrum_df["mean_intensity"])
    plt.xlabel(x_label)
    plt.ylabel("Mean intensity / reflectance")
    plt.title("Masked mean spectrum")
    plt.tight_layout()
    plt.savefig(spectrum_plot_path, dpi=200)
    plt.close()

    print(f"Saved spectrum CSV: {spectrum_csv_path}")
    print(f"Saved spectrum plot: {spectrum_plot_path}")
    print(f"Final memory: {get_memory_mb():.2f} MB")

    print("\n======================================")
    print("Segmentation benchmark completed successfully.")
    print(f"Outputs saved in: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()