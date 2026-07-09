from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from spectraflow.io import open_hsi, cube_summary, read_band, read_pixel_spectrum
from spectraflow.visualization import normalize_for_display
from spectraflow.calibration import (
    calibration_summary,
    check_calibration_compatibility,
    calibrate_cube_band,
    calibrate_pixel_spectrum,
)
from spectraflow.utils import get_memory_mb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark raw-to-reflectance calibration for one HSI cube."
    )

    parser.add_argument(
        "--sample",
        required=True,
        help="Path to sample/raw ENVI .hdr file.",
    )

    parser.add_argument(
        "--white",
        required=True,
        help="Path to white reference ENVI .hdr file.",
    )

    parser.add_argument(
        "--dark",
        required=True,
        help="Path to dark reference ENVI .hdr file.",
    )

    parser.add_argument(
        "--band",
        type=int,
        default=None,
        help="Band index to calibrate. If not provided, middle band is used.",
    )

    parser.add_argument(
        "--row",
        type=int,
        default=None,
        help="Pixel row for spectrum. If not provided, center row is used.",
    )

    parser.add_argument(
        "--col",
        type=int,
        default=None,
        help="Pixel column for spectrum. If not provided, center column is used.",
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
    output_dir = PROJECT_ROOT / "data" / "outputs" / f"calibration_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    clip_output = not args.no_clip

    print("\n======================================")
    print("SpectraFlow AI — Phase 1.5 Calibration Benchmark")
    print("======================================\n")

    print(f"Sample HDR: {args.sample}")
    print(f"White HDR:  {args.white}")
    print(f"Dark HDR:   {args.dark}")
    print(f"Initial memory: {get_memory_mb():.2f} MB\n")

    print("[1] Opening cubes...")
    sample_cube = open_hsi(args.sample)
    white_cube = open_hsi(args.white)
    dark_cube = open_hsi(args.dark)

    print("\nSample summary:")
    for key, value in cube_summary(sample_cube).items():
        print(f"  {key}: {value}")

    print("\nCalibration compatibility:")
    summary = calibration_summary(sample_cube, white_cube, dark_cube)
    for key, value in summary.items():
        print(f"  {key}: {value}")

    check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    rows, cols, bands = sample_cube.shape
    selected_band = args.band if args.band is not None else bands // 2

    row = args.row if args.row is not None else rows // 2
    col = args.col if args.col is not None else cols // 2

    print(f"\nSelected band: {selected_band}")
    print(f"Selected pixel: row={row}, col={col}")
    print(f"Clip output to 0-1: {clip_output}")
    print(f"Memory after opening metadata: {get_memory_mb():.2f} MB")

    print("\n[2] Calibrating one band...")
    raw_band = read_band(sample_cube, selected_band)
    calibrated_band = calibrate_cube_band(
        sample_cube=sample_cube,
        white_cube=white_cube,
        dark_cube=dark_cube,
        band_index=selected_band,
        clip_output=clip_output,
    )

    raw_band_display = normalize_for_display(raw_band)
    calibrated_band_display = normalize_for_display(calibrated_band)

    raw_band_path = output_dir / f"raw_band_{selected_band}.png"
    calibrated_band_path = output_dir / f"calibrated_band_{selected_band}.png"

    plt.imsave(raw_band_path, raw_band_display, cmap="gray")
    plt.imsave(calibrated_band_path, calibrated_band_display, cmap="gray")

    print(f"Saved raw band preview: {raw_band_path}")
    print(f"Saved calibrated band preview: {calibrated_band_path}")
    print(f"Memory after calibrated band: {get_memory_mb():.2f} MB")

    print("\n[3] Calibrating one pixel spectrum...")
    raw_spectrum = read_pixel_spectrum(sample_cube, row, col)
    calibrated_spectrum = calibrate_pixel_spectrum(
        sample_cube=sample_cube,
        white_cube=white_cube,
        dark_cube=dark_cube,
        row=row,
        col=col,
        clip_output=clip_output,
    )

    if sample_cube.wavelengths is not None and len(sample_cube.wavelengths) == bands:
        x_values = sample_cube.wavelengths
        x_label = "Wavelength (nm)"
        spectrum_df = pd.DataFrame(
            {
                "band_index": range(bands),
                "wavelength_nm": x_values,
                "raw_intensity": raw_spectrum,
                "calibrated_reflectance": calibrated_spectrum,
            }
        )
    else:
        x_values = range(bands)
        x_label = "Band index"
        spectrum_df = pd.DataFrame(
            {
                "band_index": range(bands),
                "raw_intensity": raw_spectrum,
                "calibrated_reflectance": calibrated_spectrum,
            }
        )

    spectrum_csv_path = output_dir / f"raw_vs_calibrated_spectrum_row{row}_col{col}.csv"
    spectrum_df.to_csv(spectrum_csv_path, index=False)

    spectrum_plot_path = output_dir / f"raw_vs_calibrated_spectrum_row{row}_col{col}.png"

    plt.figure(figsize=(10, 4))
    plt.plot(x_values, raw_spectrum, label="Raw intensity")
    plt.plot(x_values, calibrated_spectrum, label="Calibrated reflectance")
    plt.xlabel(x_label)
    plt.ylabel("Value")
    plt.title(f"Raw vs calibrated spectrum: row={row}, col={col}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(spectrum_plot_path, dpi=200)
    plt.close()

    print(f"Saved spectrum CSV: {spectrum_csv_path}")
    print(f"Saved spectrum plot: {spectrum_plot_path}")
    print(f"Final memory: {get_memory_mb():.2f} MB")

    print("\n======================================")
    print("Calibration benchmark completed successfully.")
    print(f"Outputs saved in: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()